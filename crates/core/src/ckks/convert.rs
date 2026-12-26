//! Conversion of residues from one set of primes to another.
//!
//! The converted value is the representative nearest to zero, found with a floating-point estimate of the quotient
//! (Halevi, Polyakov and Shoup, CT-RSA 2019). Near a tie the estimate may pick the other representative, which is as
//! good for the uses here.

use rayon::prelude::*;

use crate::modulus::{Factor, Modulus, Wide};
use crate::simd::{Factors, Kernel, LANES, Lanes, Prime};

#[derive(Clone, Debug)]
struct Target {
    wide: Wide,
    /// Product of the other source primes, for each source prime.
    weights: Vec<u64>,
    /// Minus the product of all source primes.
    minus_product: u64,
    /// The weights, then `minus_product`, for vectors.
    factors: Factors,
}

/// Tables from a set of source primes to a set of target primes.
#[derive(Clone, Debug)]
pub struct Converter {
    sources: Vec<(Modulus, Factor, f64)>,
    targets: Vec<Target>,
}

/// Polynomials ready to be converted to any target.
pub struct Prepared {
    n: usize,
    /// Residues times the inverse of the product of the other primes, one source after the other.
    parts: Vec<u64>,
    /// How many times the product of the sources must be subtracted, for each coefficient.
    excess: Vec<u64>,
}

impl Converter {
    /// Tables between two sets of distinct primes.
    pub fn new(sources: &[Modulus], targets: &[Modulus]) -> Self {
        let product_without = |skip: usize, m: Modulus| {
            let others = sources.iter().enumerate().filter(|&(i, _)| i != skip);
            others.fold(1, |acc, (_, s)| m.mul(acc, s.value() % m.value()))
        };
        let source =
            |(i, &m): (usize, &Modulus)| (m, m.public_factor(m.inv(product_without(i, m))), 1.0 / m.value() as f64);
        let target = |&m: &Modulus| {
            let weights: Vec<u64> = (0..sources.len()).map(|i| product_without(i, m)).collect();
            let minus_product = m.neg(product_without(usize::MAX, m));
            let factors = Factors::new(weights.iter().copied().chain([minus_product]), Prime::new(m.value()));
            Target { wide: m.wide(), weights, minus_product, factors }
        };
        Self {
            sources: sources.iter().enumerate().map(source).collect(),
            targets: targets.iter().map(target).collect(),
        }
    }

    /// Number of source primes.
    pub(crate) fn count(&self) -> usize {
        self.sources.len()
    }

    /// The factor that prepares a residue modulo source prime number `source`.
    pub(crate) fn inverse(&self, source: usize) -> u64 {
        self.sources[source].1.w
    }

    /// The factors of [`convert`] for target prime number `target`.
    pub(crate) fn factors(&self, target: usize) -> &Factors {
        &self.targets[target].factors
    }

    /// Prepares coefficients modulo each source prime.
    pub fn prepare(&self, rows: &[&[u64]]) -> Prepared {
        assert_eq!(rows.len(), self.sources.len());
        let n = rows[0].len();
        let mut parts = vec![0; n * rows.len()];
        parts.par_chunks_exact_mut(n).zip(rows).zip(&self.sources).for_each(|((out, row), &(m, inverse, _))| {
            out.iter_mut().zip(*row).for_each(|(y, &x)| *y = m.mul_factor(x, inverse));
        });
        let mut estimate = vec![0.5_f64; n];
        for (part, &(_, _, inverse)) in parts.chunks_exact(n).zip(&self.sources) {
            estimate.iter_mut().zip(part).for_each(|(e, &y)| *e += y as f64 * inverse);
        }
        Prepared { n, parts, excess: estimate.into_iter().map(|e| e as u64).collect() }
    }

    /// Writes the coefficients modulo target prime number `target`.
    pub fn write(&self, prepared: &Prepared, target: usize, out: &mut [u64]) {
        const BLOCK: usize = 256;
        let t = &self.targets[target];
        let mut sums = [0_u128; BLOCK];
        for (b, block) in out.chunks_mut(BLOCK).enumerate() {
            let range = b * BLOCK..b * BLOCK + block.len();
            for (s, &e) in sums.iter_mut().zip(&prepared.excess[range.clone()]) {
                *s = u128::from(e) * u128::from(t.minus_product);
            }
            for (part, &w) in prepared.parts.chunks_exact(prepared.n).zip(&t.weights) {
                for (s, &y) in sums.iter_mut().zip(&part[range.clone()]) {
                    *s += u128::from(y) * u128::from(w);
                }
            }
            block.iter_mut().zip(&sums).for_each(|(x, &s)| *x = t.wide.reduce(s));
        }
    }
}

/// The version of [`Converter::prepare`] with vectors. The rows hold the residues times [`Converter::inverse`], with
/// any sign, and a last row to write.
pub(crate) struct Prepare<'a> {
    pub(crate) converter: &'a Converter,
    pub(crate) rows: &'a mut [f64],
}

impl Kernel for Prepare<'_> {
    #[inline(always)]
    fn call<L: Lanes>(self) {
        let count = self.converter.sources.len();
        let n = self.rows.len() / (count + 1);
        let (parts, excess) = self.rows.split_at_mut(count * n);
        for (i, e) in excess.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
            let mut sum = L::splat(0.0);
            for (part, &(_, _, inverse)) in parts.chunks_exact(n).zip(&self.converter.sources) {
                sum = sum.add(L::load(&part.as_chunks().0[i]).times(L::splat(inverse)));
            }
            sum.round().store(e);
        }
    }
}

/// The version of [`Converter::write`] with vectors: the sum of the prepared `rows` times their `factors`, at most
/// 0.51 q in absolute value.
#[inline(always)]
pub(crate) fn convert<L: Lanes>((rows, factors): (&[f64], &Factors), out: &mut [f64], q: Prime<L>) {
    let n = out.len();
    for (i, out) in out.as_chunks_mut().0.iter_mut().enumerate() {
        let mut sum = L::splat(0.0);
        for (k, row) in rows.chunks_exact(n).enumerate() {
            sum = sum.add(L::load(&row.as_chunks().0[i]).mul_factor(factors.one(k), q));
            if k % 8 == 7 {
                sum = sum.reduce(q);
            }
        }
        sum.reduce(q).store(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modulus::primes;

    #[test]
    fn converted_values_are_the_centered_ones() {
        let q: Vec<Modulus> =
            [primes(30, 1 << 11, 1), primes(50, 1 << 11, 4)].concat().into_iter().map(Modulus::new).collect();
        for count in 1..=2 {
            let (from, to) = q.split_at(count);
            let c = Converter::new(from, to);
            let product: i128 = from.iter().map(|m| i128::from(m.value())).product();
            let values =
                [0, 1, -1, 12_345, -(product / 3), product / 2 - product / 1000, -(product / 2) + product / 1000];
            let rows: Vec<Vec<u64>> = from.iter().map(|m| values.map(|x| m.from_integer(x)).to_vec()).collect();
            let prepared = c.prepare(&rows.iter().map(Vec::as_slice).collect::<Vec<_>>());
            for (t, m) in to.iter().enumerate() {
                let mut out = [0; 7];
                c.write(&prepared, t, &mut out);
                assert_eq!(out, values.map(|x| m.from_integer(x)));
            }
        }
    }
}
