//! Secret keys, and the evaluation keys that let a server multiply and rotate.
//!
//! An evaluation key encrypts another secret `t` under the secret `s`, once for each digit of the primes: part `j` is
//! `(b, a)` with `b = e - a s + P t` modulo the primes of digit `j` and `b = e - a s` modulo the others, where `P` is
//! the product of the special primes. The `a` are expanded from a public seed, so only the `b` are stored.

use std::collections::BTreeMap;

use rayon::prelude::*;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use super::context::Context;
use super::integers::{Integers, Masks};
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
        let s = Integers::small(std::iter::repeat_with(|| sampler.ternary()), c.size());
        let mut rows = vec![0; c.tables().len() * c.size()];
        c.transform(&s, None, &mut rows);
        Self { seed, rows }
    }
}

/// Uniform rows for the first `count` tables. Row `i` is stream `first + i` of the seed.
pub(super) fn uniform(c: &Context, seed: &Seed, first: u64, count: usize) -> Rows {
    let mut out = Rows::unspecified(count * c.size());
    c.for_rows(&mut out, |i, row| seed.sampler(first + i as u64).uniform(c.tables()[i].modulus(), row));
    out
}

/// Gaussian errors, from a seed that nobody else knows.
pub(super) fn errors(c: &Context, seed: &Seed, stream: u64) -> Integers {
    let mut sampler = seed.sampler(stream);
    Integers::small(std::iter::repeat_with(|| sampler.gaussian()), c.size())
}

/// One digit of a [`SwitchKey`]: transformed rows for every prime of the chain, then the special ones.
pub(super) struct Part {
    pub(super) b: Rows,
    pub(super) a: Rows,
}

/// Turns something multiplied by one secret into something multiplied by another.
pub struct SwitchKey {
    /// What generates the rows `a`. Keys that several parties made together have none.
    pub(super) seed: Option<Seed>,
    pub(super) parts: Vec<Part>,
}

fn stream(digit: usize) -> u64 {
    (digit as u64) << 32
}

impl SwitchKey {
    /// The key from the secret with the transformed rows `from` to the one with the rows `to`.
    fn new(c: &Context, from: &[u64], to: &[u64]) -> Self {
        let seed = Seed::random();
        Self { parts: Self::encrypt(c, &seed, Some(from), to), seed: Some(seed) }
    }

    /// Encryptions of `from`, or of zero, with the rows `a` of `seed`.
    fn encrypt(c: &Context, seed: &Seed, from: Option<&[u64]>, to: &[u64]) -> Vec<Part> {
        let noise = Seed::random();
        let digits = c.digits(c.chain().primes.len());
        let part = |(j, digit): (usize, &std::ops::Range<usize>)| {
            let a = uniform(c, seed, stream(j), c.tables().len());
            let mut b = Rows::unspecified(a.len());
            let masks = Masks { a: &a, s: to, plain: from.map(|from| (digit.clone(), from)) };
            c.transform(&errors(c, &noise, j as u64), Some(&masks), &mut b);
            Part { b, a }
        };
        digits.par_iter().enumerate().map(part).collect()
    }

    /// The rows `b` of the key that one party can compute, for the rows `a` that every party has.
    pub(super) fn shares(c: &Context, seed: &Seed, from: Option<&[u64]>, to: &[u64]) -> Vec<Rows> {
        Self::encrypt(c, seed, from, to).into_iter().map(|part| part.b).collect()
    }

    /// The key with these rows `b` and `a`.
    pub(super) fn from_both(rows: impl Iterator<Item = (Rows, Rows)>) -> Self {
        Self { seed: None, parts: rows.map(|(b, a)| Part { b, a }).collect() }
    }

    /// The key with these rows `b` and the rows `a` of `seed`.
    pub(super) fn from_rows(c: &Context, seed: Seed, b: Vec<Rows>) -> Self {
        let part = |(j, b)| Part { b, a: uniform(c, &seed, stream(j), c.tables().len()) };
        Self { parts: b.into_par_iter().enumerate().map(part).collect(), seed: Some(seed) }
    }
}

/// A key for one rotation, with the order of the evaluations after it.
pub(super) struct Rotation {
    pub(super) key: SwitchKey,
    pub(super) order: Vec<u32>,
}

/// The rotations by `steps` slots that need a key, in order.
pub(super) fn normalized(c: &Context, steps: &[usize]) -> Vec<usize> {
    let mut steps: Vec<usize> = steps.iter().map(|k| k % c.slots()).filter(|&k| k > 0).collect();
    steps.sort_unstable();
    steps.dedup();
    steps
}

/// The secret to which the key of a rotation by `k` slots leads. The switch happens before the rotation, which must
/// give the secret back.
pub(super) fn rotation_target(c: &Context, secret: &Secret, k: usize) -> Zeroizing<Vec<u64>> {
    let back = c.permutation(c.rotation(c.slots() - k));
    let mut rows = Zeroizing::new(vec![0; secret.rows.len()]);
    c.for_rows(&mut rows, |i, row| {
        let from = &secret.rows[i * c.size()..][..c.size()];
        row.iter_mut().zip(&back).for_each(|(x, &j)| *x = from[j as usize]);
    });
    rows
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
        let rotation = |k: usize| (k, SwitchKey::new(c, &secret.rows, &rotation_target(c, secret, k)));
        Self::from_switch_keys(c, relinearization, normalized(c, steps).into_iter().map(rotation))
    }

    /// The keys with these parts.
    pub(super) fn from_switch_keys(
        c: &Context,
        relinearization: SwitchKey,
        rotations: impl IntoIterator<Item = (usize, SwitchKey)>,
    ) -> Self {
        let rotation = |(k, key)| (k, Rotation { key, order: c.permutation(c.rotation(k)) });
        Self { relinearization, rotations: rotations.into_iter().map(rotation).collect() }
    }

    /// The rotations that the keys allow.
    pub fn steps(&self) -> impl Iterator<Item = usize> + '_ {
        self.rotations.keys().copied()
    }
}
