//! Secret keys, and the evaluation keys that let a server multiply and rotate.
//!
//! An evaluation key encrypts another secret `t` under the secret `s`, once for each digit of the primes: part `j` is
//! `(b, a)` with `b = e - a s + P t` modulo the primes of digit `j` and `b = e - a s` modulo the others, where `P` is
//! the product of the special primes. The `a` are expanded from a public seed, so only the `b` are stored. Whoever makes
//! the keys to send them does not hold the `a` either: they are expanded when a key is used, or when a server reads it.
//!
//! The key of a rotation has only the primes of the highest level where the rotation is used: it is the key for every
//! level without the rows and the digits that nothing would read.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use rayon::prelude::*;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use super::cipher::Error;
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

/// Uniform rows for the first `count` tables. The row of table `i` is stream `first + i` of the seed.
pub(super) fn uniform(c: &Context, seed: &Seed, first: u64, count: usize) -> Rows {
    let mut out = Rows::unspecified(count * c.size());
    c.for_rows(&mut out, |i, out| uniform_row(c, seed, first, i, out));
    out
}

fn uniform_row(c: &Context, seed: &Seed, first: u64, table: usize, out: &mut [u64]) {
    seed.sampler(first + table as u64).uniform(c.tables()[table].modulus(), out);
}

/// Gaussian errors, from a seed that nobody else knows.
pub(super) fn errors(c: &Context, seed: &Seed, stream: u64) -> Integers {
    let mut sampler = seed.sampler(stream);
    Integers::small(std::iter::repeat_with(|| sampler.gaussian()), c.size())
}

/// One digit of a [`SwitchKey`]: transformed rows for the primes of its level, then the special ones.
pub(super) struct Part {
    pub(super) b: Rows,
    a: OnceLock<Rows>,
}

impl Part {
    /// The rows `a`, after [`SwitchKey::expand`].
    pub(super) fn a(&self) -> &[u64] {
        self.a.get().expect("the key was expanded")
    }
}

/// Turns something multiplied by one secret into something multiplied by another.
pub struct SwitchKey {
    /// Primes of the highest level that it can switch.
    pub(super) count: usize,
    /// What generates the rows `a`. Keys that several parties made together have none.
    pub(super) seed: Option<Seed>,
    pub(super) parts: Vec<Part>,
}

fn stream(digit: usize) -> u64 {
    (digit as u64) << 32
}

impl SwitchKey {
    /// The key from the secret with the transformed rows `from` to the one with the rows `to`, for ciphertexts with at
    /// most `count` primes.
    fn new(c: &Context, count: usize, from: &[u64], to: &[u64]) -> Self {
        let seed = Seed::random();
        let part = |b| Part { b, a: OnceLock::new() };
        let parts = Self::shares(c, count, &seed, Some(from), to).into_iter().map(part).collect();
        Self { count, parts, seed: Some(seed) }
    }

    /// Computes the rows `a` that are missing. It comes before each use of the key.
    pub(super) fn expand(&self, c: &Context) {
        let missing = |part: &Part| part.a.get().is_none();
        let Some(seed) = self.seed.as_ref().filter(|_| self.parts.iter().any(missing)) else { return };
        self.parts.par_iter().enumerate().for_each(|(j, part)| {
            // on this thread only, so that a thread that waits for these rows never waits for itself
            part.a.get_or_init(|| Self::rows_a_here(c, self.count, seed, j));
        });
    }

    /// The row of a part for a row of a ciphertext with `count` primes and then the special ones.
    pub(super) fn row(&self, row: usize, count: usize) -> usize {
        if row < count { row } else { row - count + self.count }
    }

    /// The rows `b` that encrypt `from`, or zero, with the rows `a` of `seed`. When several parties make a key, each one
    /// computes its share with them.
    pub(super) fn shares(c: &Context, count: usize, seed: &Seed, from: Option<&[u64]>, to: &[u64]) -> Vec<Rows> {
        let noise = Seed::random();
        let digits = c.digits(count);
        let part = |(j, digit): (usize, &std::ops::Range<usize>)| {
            let a = Self::rows_a(c, count, seed, j);
            let mut b = Rows::unspecified(a.len());
            let masks = Masks { a: &a, s: to, plain: from.map(|from| (digit.clone(), from)) };
            c.transform_for(|row| c.table_of_row(row, count), &errors(c, &noise, j as u64), Some(&masks), &mut b);
            b
        };
        digits.par_iter().enumerate().map(part).collect()
    }

    /// The rows `a` of digit `j`.
    fn rows_a(c: &Context, count: usize, seed: &Seed, j: usize) -> Rows {
        let mut out = Rows::unspecified((count + c.chain().special.len()) * c.size());
        c.for_rows(&mut out, |row, out| uniform_row(c, seed, stream(j), c.table_of_row(row, count), out));
        out
    }

    /// [`SwitchKey::rows_a`] on this thread only.
    fn rows_a_here(c: &Context, count: usize, seed: &Seed, j: usize) -> Rows {
        let mut out = Rows::unspecified((count + c.chain().special.len()) * c.size());
        for (row, out) in out.chunks_exact_mut(c.size()).enumerate() {
            uniform_row(c, seed, stream(j), c.table_of_row(row, count), out);
        }
        out
    }

    /// The key with these rows `b` and `a`, for `count` primes.
    pub(super) fn from_both(count: usize, rows: impl Iterator<Item = (Rows, Rows)>) -> Self {
        Self { count, seed: None, parts: rows.map(|(b, a)| Part { b, a: a.into() }).collect() }
    }

    /// The key with these rows `b` and the rows `a` of `seed`, for `count` primes.
    pub(super) fn from_rows(c: &Context, count: usize, seed: Seed, b: Vec<Rows>) -> Self {
        let part = |(j, b)| Part { b, a: Self::rows_a(c, count, &seed, j).into() };
        Self { count, parts: b.into_par_iter().enumerate().map(part).collect(), seed: Some(seed) }
    }
}

/// A key for one rotation, with the order of the evaluations after it.
pub(super) struct Rotation {
    /// The highest level that it can rotate.
    pub(super) level: usize,
    pub(super) key: SwitchKey,
    pub(super) order: Vec<u32>,
}

impl Rotation {
    pub(super) fn new(c: &Context, k: usize, key: SwitchKey) -> Self {
        Self { level: key.count - c.count(0), key, order: c.permutation(c.rotation(k)) }
    }
}

/// A rotation of a computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    /// The slots by which it moves the values to the left.
    pub by: usize,
    /// The highest level where it happens. A lower one makes a smaller key.
    pub level: usize,
}

impl Context {
    /// Rotations by `steps` slots, at any level.
    pub fn steps(&self, steps: &[usize]) -> Vec<Step> {
        steps.iter().map(|&by| Step { by, level: self.top() }).collect()
    }
}

/// The rotations that need a key, in order, each one once and with its highest level.
pub(super) fn normalized(c: &Context, steps: &[Step]) -> Vec<Step> {
    let mut highest = BTreeMap::new();
    for step in steps.iter().filter(|step| step.by % c.slots() > 0) {
        let level = highest.entry(step.by % c.slots()).or_insert(0);
        *level = step.level.min(c.top()).max(*level);
    }
    highest.into_iter().map(|(by, level)| Step { by, level }).collect()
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
    /// The keys for products and for the rotations `steps`.
    pub fn new(c: &Context, secret: &Secret, steps: &[Step]) -> Self {
        let mut square = Zeroizing::new(secret.rows.clone());
        c.for_rows(&mut square, |i, row| {
            let m = c.tables()[i].modulus();
            row.iter_mut().for_each(|x| *x = m.mul(*x, *x));
        });
        let relinearization = SwitchKey::new(c, c.count(c.top()), &square, &secret.rows);
        let rotation = |Step { by, level }: Step| {
            (by, SwitchKey::new(c, c.count(level), &secret.rows, &rotation_target(c, secret, by)))
        };
        Self::from_switch_keys(c, relinearization, normalized(c, steps).into_iter().map(rotation))
    }

    /// The keys with these parts.
    pub(super) fn from_switch_keys(
        c: &Context,
        relinearization: SwitchKey,
        rotations: impl IntoIterator<Item = (usize, SwitchKey)>,
    ) -> Self {
        let rotation = |(k, key)| (k, Rotation::new(c, k, key));
        Self { relinearization, rotations: rotations.into_iter().map(rotation).collect() }
    }

    /// The rotations that the keys allow, with their highest levels.
    pub fn steps(&self) -> impl Iterator<Item = Step> + '_ {
        self.rotations.iter().map(|(&by, rotation)| Step { by, level: rotation.level })
    }

    /// The key to rotate a ciphertext at `level` by `k` slots.
    pub(super) fn rotation(&self, level: usize, k: usize) -> Result<&Rotation, Error> {
        self.rotations.get(&k).filter(|r| level <= r.level).ok_or(Error::NoRotation(k))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ckks::Shape;

    #[test]
    fn a_new_key_holds_only_what_it_sends() {
        let shape = Shape { n: 1 << 11, depth: 2, scale_bits: 40, base_bits: 60, special: 2, special_bits: 50 };
        let c = Context::new(shape, None).expect("possible");
        let s = Secret::random(&c);
        let sent = EvaluationKeys::new(&c, &s, &c.steps(&[1]));
        let bytes = sent.to_bytes();
        let received = EvaluationKeys::from_bytes(&c, &bytes).expect("just written");
        let parts = |keys: &EvaluationKeys| keys.rotations[&1].key.parts.iter().all(|part| part.a.get().is_some());
        assert!(!parts(&sent) && parts(&received));
        let x = c.encrypt(&s, &[1.0, 2.0, 3.0]);
        let [here, there] = [&sent, &received].map(|keys| c.rotate(keys, &x, 1).expect("it has the key").to_bytes());
        assert!(here == there && parts(&sent) && sent.to_bytes() == bytes);
    }
}
