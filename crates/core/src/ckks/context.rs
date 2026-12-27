//! Polynomials modulo the primes of a chain, and the operations that change their set of primes.
//!
//! A polynomial is a flat vector of rows of `n` residues, one row for each prime, normally transformed. The rows are
//! those of the primes of a level, sometimes followed by those of the special primes.

use std::ops::Range;

use rayon::prelude::*;
use zeroize::Zeroizing;

use super::chain::{Chain, Shape};
use super::convert::Converter;
use super::embedding::Embedding;
use super::integers::Integers;
use super::memory::Rows;
use crate::modulus::{Factor, Modulus, Wide, reduce_once};
use crate::ntt::Ntt;
use crate::ring::to_double;
use crate::security::Security;

/// Below this number of residues, cheap loops run on one thread.
const PARALLEL: usize = 1 << 16;

/// Division by the product of the last primes of a polynomial.
#[derive(Clone, Debug)]
pub(super) struct Divider {
    pub(super) converter: Converter,
    /// Inverse of the product modulo each prime that is kept.
    pub(super) inverses: Vec<Factor>,
}

impl Divider {
    fn new(removed: &[Modulus], kept: &[Modulus]) -> Self {
        let inverse = |&m: &Modulus| {
            let product = removed.iter().fold(1, |acc, r| m.mul(acc, r.value() % m.value()));
            m.public_factor(m.inv(product))
        };
        Self { converter: Converter::new(removed, kept), inverses: kept.iter().map(inverse).collect() }
    }
}

/// Tables shared by every operation of one computation. They hold no secret.
#[derive(Debug)]
pub struct Context {
    chain: Chain,
    /// Transform tables of the primes of the chain, then of the special primes.
    tables: Vec<Ntt>,
    wides: Vec<Wide>,
    pub(super) embedding: Embedding,
    /// For each prime `i`, from the primes of its digit up to `i` to every prime.
    raise: Vec<Converter>,
    /// Division by the special primes.
    pub(super) lower: Divider,
    /// For each level above 0, division by its prime.
    pub(super) rescale: Vec<Divider>,
    /// For each level above 0, division by its prime and by the special primes.
    pub(super) lower_and_rescale: Vec<Divider>,
    /// Product of the special primes modulo each prime of the chain.
    special_product: Vec<Factor>,
}

impl Context {
    /// The tables of `shape`, or `None` when no chain has it or when it does not reach `security`. `None` as the
    /// security accepts any modulus, for tests.
    pub fn new(shape: Shape, security: Option<Security>) -> Option<Self> {
        let secure = |chain: &Chain| security.is_none_or(|level| chain.is_secure(level));
        Chain::new(shape).filter(secure).map(Self::from_chain)
    }

    /// The tables of a chain, whose security was checked.
    pub(super) fn from_chain(chain: Chain) -> Self {
        let moduli: Vec<Modulus> = chain.primes.iter().chain(&chain.special).map(|&q| Modulus::new(q)).collect();
        let (primes, special) = moduli.split_at(chain.primes.len());
        let raise = (0..primes.len()).map(|i| {
            let start = chain.digits.iter().rev().find(|&&end| end <= i).copied().unwrap_or(0);
            Converter::new(&primes[start..=i], &moduli)
        });
        let levels = chain.base..primes.len();
        let rescale = levels.clone().map(|i| Divider::new(&primes[i..=i], &primes[..i]));
        let both = levels.map(|i| Divider::new(&[&primes[i..=i], special].concat(), &primes[..i]));
        let special_product =
            primes.iter().map(|&m| m.public_factor(special.iter().fold(1, |acc, p| m.mul(acc, p.value() % m.value()))));
        Self {
            tables: moduli.par_iter().map(|&m| Ntt::new(m, chain.shape.n)).collect(),
            wides: moduli.iter().map(|m| m.wide()).collect(),
            embedding: Embedding::new(chain.shape.n),
            raise: raise.collect(),
            lower: Divider::new(special, primes),
            rescale: rescale.collect(),
            lower_and_rescale: both.collect(),
            special_product: special_product.collect(),
            chain,
        }
    }

    /// The primes and the scales.
    pub fn chain(&self) -> &Chain {
        &self.chain
    }

    /// Number of coefficients.
    pub fn size(&self) -> usize {
        self.chain.shape.n
    }

    /// Number of slots.
    pub fn slots(&self) -> usize {
        self.size() / 2
    }

    /// Level of a new ciphertext.
    pub fn top(&self) -> usize {
        self.chain.shape.depth
    }

    /// Scale of a level.
    pub fn scale(&self, level: usize) -> f64 {
        self.chain.scales[level]
    }

    /// Number of primes at a level.
    pub(super) fn count(&self, level: usize) -> usize {
        self.chain.base + level
    }

    /// Transform tables: primes of the chain, then special primes.
    pub(super) fn tables(&self) -> &[Ntt] {
        &self.tables
    }

    #[cfg(test)]
    pub(super) fn without_vectors(&mut self) {
        self.tables.iter_mut().for_each(Ntt::without_vectors);
    }

    pub(super) fn special_product(&self) -> &[Factor] {
        &self.special_product
    }

    /// The table of a row of a polynomial with the first `count` primes and then the special ones.
    pub(super) fn table_of_row(&self, row: usize, count: usize) -> usize {
        if row < count { row } else { row - count + self.chain.primes.len() }
    }

    pub(super) fn wide(&self, table: usize) -> Wide {
        self.wides[table]
    }

    /// Calls `f(row number, row)` for every row, on several threads when the polynomial is large.
    pub(super) fn for_rows(&self, rows: &mut [u64], f: impl Fn(usize, &mut [u64]) + Sync + Send) {
        let n = self.size();
        if rows.len() >= PARALLEL {
            rows.par_chunks_exact_mut(n).enumerate().for_each(|(i, row)| f(i, row));
        } else {
            rows.chunks_exact_mut(n).enumerate().for_each(|(i, row)| f(i, row));
        }
    }

    /// Calls `f(row number, row of a, row of b)` for every row.
    pub(super) fn for_row_pairs(
        &self,
        a: &mut [u64],
        b: &mut [u64],
        f: impl Fn(usize, &mut [u64], &mut [u64]) + Sync + Send,
    ) {
        let n = self.size();
        if a.len() >= PARALLEL / 2 {
            let pairs = a.par_chunks_exact_mut(n).zip(b.par_chunks_exact_mut(n)).enumerate();
            pairs.for_each(|(i, (x, y))| f(i, x, y));
        } else {
            let pairs = a.chunks_exact_mut(n).zip(b.chunks_exact_mut(n)).enumerate();
            pairs.for_each(|(i, (x, y))| f(i, x, y));
        }
    }

    /// Real slots as a transformed polynomial over the first `count` primes. For public values.
    pub(super) fn transform_slots(&self, slots: &[f64], scale: f64, count: usize) -> Rows {
        let mut out = Rows::unspecified(count * self.size());
        self.transform(&self.integers(slots, scale), None, &mut out);
        out
    }

    /// The coefficients of the polynomial with these slots, times `scale`.
    pub(super) fn integers(&self, slots: &[f64], scale: f64) -> Integers {
        Integers::rounded(&Zeroizing::new(self.embedding.coefficients(slots, scale)))
    }

    /// Rows that have all of a decrypted polynomial, whose coefficients are far below `2^120`.
    pub(super) fn rows_to_decrypt(&self, count: usize) -> usize {
        let bits = self.tables[..count].iter().scan(0, |sum, t| {
            *sum += t.modulus().bits();
            Some(*sum)
        });
        bits.take_while(|&sum| sum <= 120).count()
    }

    /// Divides by the primes of the rows after `kept`, rounding.
    fn divide(&self, divider: &Divider, rows: &mut Rows, kept: usize, first_table: impl Fn(usize) -> usize + Sync) {
        let n = self.size();
        let (keep, remove) = rows.split_at_mut(kept * n);
        remove.par_chunks_exact_mut(n).enumerate().for_each(|(i, row)| self.tables[first_table(i)].inverse(row));
        let prepared = divider.converter.prepare(&remove.chunks_exact(n).collect::<Vec<_>>());
        keep.par_chunks_exact_mut(n).enumerate().for_each_init(
            || vec![0; n],
            |rest, (i, row)| {
                divider.converter.write(&prepared, i, rest);
                self.tables[i].forward(rest);
                let (m, inverse) = (self.tables[i].modulus(), divider.inverses[i]);
                row.iter_mut().zip(rest).for_each(|(x, r)| *x = m.mul_factor(*x + m.value() - *r, inverse));
            },
        );
        rows.truncate(kept * n);
    }

    /// Divides a polynomial at `level > 0` by the prime of the level.
    pub(super) fn rescale(&self, rows: &mut Rows, level: usize) {
        let kept = self.count(level) - 1;
        self.divide(&self.rescale[level - 1], rows, kept, |_| kept);
    }

    /// Divides a polynomial with special rows by the special primes.
    pub(super) fn lower(&self, rows: &mut Rows, level: usize) {
        let count = self.count(level);
        self.divide(&self.lower, rows, count, |i| self.table_of_row(count + i, count));
    }

    /// [`Context::lower`] and [`Context::rescale`] at once.
    pub(super) fn lower_and_rescale(&self, rows: &mut Rows, level: usize) {
        let count = self.count(level);
        self.divide(&self.lower_and_rescale[level - 1], rows, count - 1, |i| self.table_of_row(count - 1 + i, count));
    }

    /// The digits of a polynomial with the first `count` primes, as ranges of rows.
    pub(super) fn digits(&self, count: usize) -> Vec<Range<usize>> {
        let starts = std::iter::once(0).chain(self.chain.digits.iter().copied());
        starts.zip(&self.chain.digits).map(|(s, &e)| s..e.min(count)).filter(|r| r.start < r.end).collect()
    }

    pub(super) fn raise(&self, digit: &Range<usize>) -> &Converter {
        &self.raise[digit.end - 1]
    }

    /// Where each evaluation of `m(X^g)` is among the evaluations of `m`.
    pub(super) fn permutation(&self, g: usize) -> Vec<u32> {
        let n = self.size();
        let shift = usize::BITS - n.trailing_zeros();
        let position = |i: usize| i.reverse_bits() >> shift;
        (0..n).map(|i| position((((2 * position(i) + 1) * g) % (2 * n)) / 2) as u32).collect()
    }

    /// The exponent `g` for which `X -> X^g` moves slot `j + k` to slot `j`.
    pub(super) fn rotation(&self, k: usize) -> usize {
        (0..k % self.slots()).fold(1, |g, _| g * 5 % (2 * self.size()))
    }

    /// Centered values of the coefficients of a transformed polynomial, from its first primes.
    pub(super) fn centered(&self, rows: &[u64]) -> Vec<f64> {
        let n = self.size();
        let count = self.rows_to_decrypt(rows.len() / n);
        let mut digits = Zeroizing::new(rows[..count * n].to_vec());
        self.for_rows(&mut digits, |i, row| self.tables[i].inverse(row));
        // mixed-radix digits: x = d0 + q0 (d1 + q1 (d2 + ...))
        for i in 1..count {
            let (done, rest) = digits.split_at_mut(i * n);
            let m = self.tables[i].modulus();
            for (j, known) in done.chunks_exact(n).enumerate() {
                let inverse = m.public_factor(m.inv(self.tables[j].modulus().value() % m.value()));
                let one = m.public_factor(1);
                for (x, &d) in rest[..n].iter_mut().zip(known) {
                    *x = m.mul_factor(reduce_once(*x + m.value() - m.mul_factor(d, one), m.value()), inverse);
                }
            }
        }
        let moduli: Vec<i128> = (0..count).map(|i| i128::from(self.tables[i].modulus().value())).collect();
        let whole: i128 = moduli.iter().product();
        let value = |j: usize| {
            let x = (0..count).rev().fold(0, |acc, i| acc * moduli[i] + i128::from(digits[i * n + j]));
            to_double(x - (whole & !((2 * x - whole) >> 127)))
        };
        (0..n).map(value).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> Context {
        Context::new(Shape { n: 1 << 10, depth: 4, scale_bits: 40, base_bits: 60, special: 2, special_bits: 50 }, None)
            .unwrap()
    }

    #[test]
    fn insecure_parameters_need_an_explicit_choice() {
        let shape = Shape { n: 1 << 12, depth: 3, scale_bits: 40, base_bits: 60, special: 2, special_bits: 50 };
        assert!(Context::new(shape, Some(Security::Bits128)).is_none());
        assert!(Context::new(shape, None).is_some());
        let chosen = Chain::choose(&[1 << 14], 3, 40, 60, Some(Security::Bits192)).unwrap();
        assert!(Context::new(chosen.shape, Some(Security::Bits192)).is_some());
    }

    #[test]
    fn slots_survive_the_transform() {
        let c = context();
        let x: Vec<f64> = (0..c.slots()).map(|i| (i as f64).sin() * 50.0).collect();
        let rows = c.transform_slots(&x, c.scale(4), c.count(4));
        let back = c.embedding.slot_values(&c.centered(&rows), c.scale(4));
        assert!(back.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-9));
    }

    #[test]
    fn divisions_round_to_the_nearest() {
        let c = context();
        let q = i128::from(c.chain.primes[c.count(3)]);
        let x: Vec<f64> = (0..1024).map(|i| f64::from(i - 500) * 1_234_567_891_237.0).collect();
        let mut rows = Rows::unspecified(c.count(4) * c.size());
        c.transform(&Integers::rounded(&x), None, &mut rows);
        c.rescale(&mut rows, 4);
        for (got, &x) in c.centered(&rows).iter().zip(&x) {
            assert!((got - x / q as f64).abs() <= 0.5 + 1e-9);
        }
    }

    #[test]
    fn permutations_rotate_the_slots() {
        let c = context();
        let x: Vec<f64> = (0..c.slots()).map(|i| (i as f64).cos()).collect();
        let rows = c.transform_slots(&x, 1e9, 2);
        for k in [0, 1, 5, 511] {
            let p = c.permutation(c.rotation(k));
            let moved: Vec<u64> = rows.chunks_exact(c.size()).flat_map(|r| p.iter().map(|&i| r[i as usize])).collect();
            let back = c.embedding.slot_values(&c.centered(&moved), 1e9);
            assert!((0..512).all(|j| (back[j] - x[(j + k) % 512]).abs() < 1e-6), "k = {k}");
        }
    }
}
