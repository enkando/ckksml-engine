//! Secret keys, and the evaluation keys that let a server multiply and rotate.
//!
//! An evaluation key encrypts another secret `t` under the secret `s`, once for each digit of the primes: part `j` is
//! `(b, a)` with `b = e - a s + P t` modulo the primes of digit `j` and `b = e - a s` modulo the others, where `P` is
//! the product of the special primes. The `a` are expanded from a public seed, so only the `b` are stored.

use std::collections::BTreeMap;

use rayon::prelude::*;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use super::context::Context;
use super::memory::Rows;
use crate::sample::Seed;

/// Transformed ternary polynomial over every prime. Erased from memory when dropped.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct Secret {
    seed: Seed,
    pub(super) rows: Vec<u64>,
}

impl Secret {
    /// A new key, from the randomness of the operating system.
    pub fn random(c: &Context) -> Self {
        Self::from_seed(c, Seed::random())
    }

    /// The seed, as secret as the key.
    pub fn seed(&self) -> &Seed {
        &self.seed
    }

    /// The key of a stored seed.
    pub fn from_seed(c: &Context, seed: Seed) -> Self {
        let mut sampler = seed.sampler(0);
        let s: Zeroizing<Vec<i64>> = Zeroizing::new((0..c.size()).map(|_| sampler.ternary()).collect());
        Self { seed, rows: small(c, &s, c.tables().len()) }
    }
}

/// A polynomial with small coefficients, transformed over the first `count` tables.
pub(super) fn small(c: &Context, x: &[i64], count: usize) -> Vec<u64> {
    let mut out = vec![0; count * c.size()];
    c.for_rows(&mut out, |i, row| {
        let table = &c.tables()[i];
        row.iter_mut().zip(x).for_each(|(r, &v)| *r = table.modulus().from_signed(v));
        table.forward(row);
    });
    out
}

/// Uniform rows for the first `count` tables. Row `i` is stream `first + i` of the seed.
pub(super) fn uniform(c: &Context, seed: &Seed, first: u64, count: usize) -> Rows {
    let mut out = Rows::unspecified(count * c.size());
    c.for_rows(&mut out, |i, row| seed.sampler(first + i as u64).uniform(c.tables()[i].modulus(), row));
    out
}

/// Gaussian errors, from a seed that nobody else knows.
pub(super) fn errors(c: &Context, seed: &Seed, stream: u64) -> Zeroizing<Vec<i64>> {
    let mut sampler = seed.sampler(stream);
    Zeroizing::new((0..c.size()).map(|_| sampler.gaussian()).collect())
}

/// One digit of a [`SwitchKey`]: transformed rows for every prime of the chain, then the special ones.
pub(super) struct Part {
    pub(super) b: Rows,
    pub(super) a: Rows,
}

/// Turns something multiplied by one secret into something multiplied by another.
pub struct SwitchKey {
    pub(super) seed: Seed,
    pub(super) parts: Vec<Part>,
}

fn stream(digit: usize) -> u64 {
    (digit as u64) << 32
}

impl SwitchKey {
    /// The key from the secret with the transformed rows `from` to the one with the rows `to`.
    fn new(c: &Context, from: &[u64], to: &[u64]) -> Self {
        let (seed, noise) = (Seed::random(), Seed::random());
        let digits = c.digits(c.chain().primes.len());
        let part = |(j, digit): (usize, &std::ops::Range<usize>)| {
            let a = uniform(c, &seed, stream(j), c.tables().len());
            // no longer secret once the masks are added
            let mut b = Rows::copied(&Zeroizing::new(small(c, &errors(c, &noise, j as u64), c.tables().len())));
            let n = c.size();
            c.for_rows(&mut b, |i, row| {
                let (m, at) = (c.tables()[i].modulus(), i * n..(i + 1) * n);
                for ((x, &a), &s) in row.iter_mut().zip(&a[at.clone()]).zip(&to[at.clone()]) {
                    *x = m.sub(*x, m.mul(a, s));
                }
                if digit.contains(&i) {
                    let p = c.special_product()[i];
                    row.iter_mut().zip(&from[at]).for_each(|(x, &t)| *x = m.add(*x, m.mul_factor(t, p)));
                }
            });
            Part { b, a }
        };
        Self { parts: digits.par_iter().enumerate().map(part).collect(), seed }
    }

    /// The key with these rows `b` and the rows `a` of `seed`.
    pub(super) fn from_rows(c: &Context, seed: Seed, b: Vec<Rows>) -> Self {
        let part = |(j, b)| Part { b, a: uniform(c, &seed, stream(j), c.tables().len()) };
        Self { parts: b.into_par_iter().enumerate().map(part).collect(), seed }
    }
}

/// A key for one rotation, with the order of the evaluations after it.
pub(super) struct Rotation {
    pub(super) key: SwitchKey,
    pub(super) order: Vec<u32>,
}

/// What a server needs to compute. It cannot decrypt.
pub struct EvaluationKeys {
    pub(super) relinearization: SwitchKey,
    pub(super) rotations: BTreeMap<usize, Rotation>,
}

impl EvaluationKeys {
    /// The keys for products and for rotations by `steps` slots.
    pub fn new(c: &Context, secret: &Secret, steps: &[usize]) -> Self {
        let mut square = Zeroizing::new(secret.rows.clone());
        c.for_rows(&mut square, |i, row| {
            let m = c.tables()[i].modulus();
            row.iter_mut().for_each(|x| *x = m.mul(*x, *x));
        });
        let relinearization = SwitchKey::new(c, &square, &secret.rows);
        let mut steps: Vec<usize> = steps.iter().map(|k| k % c.slots()).filter(|&k| k > 0).collect();
        steps.sort_unstable();
        steps.dedup();
        let rotation = |&k: &usize| {
            // the switch happens before the rotation, which must give the secret back
            let back = c.permutation(c.rotation(c.slots() - k));
            let rows = secret.rows.chunks_exact(c.size()).flat_map(|r| back.iter().map(|&i| r[i as usize]));
            let key = SwitchKey::new(c, &secret.rows, &Zeroizing::new(rows.collect::<Vec<u64>>()));
            (k, Rotation { key, order: c.permutation(c.rotation(k)) })
        };
        Self { relinearization, rotations: steps.iter().map(rotation).collect() }
    }

    /// The rotations that the keys allow.
    pub fn steps(&self) -> impl Iterator<Item = usize> + '_ {
        self.rotations.keys().copied()
    }
}
