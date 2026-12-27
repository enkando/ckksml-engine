//! Integer polynomials on their way to an encryption: messages, errors and secrets.
//!
//! They are erased when dropped, and what happens to them takes a time that does not depend on their values.

use std::ops::Range;

use rayon::prelude::*;
use zeroize::Zeroizing;

use super::context::Context;
use super::vector::Transform;
use crate::simd::run;

/// Words of the coefficients of a message.
const WORDS: usize = 3;

/// `1.5 * 2^52`: a number below `2^51` in absolute value is rounded to an integer when it is added.
const ROUND: f64 = 6_755_399_441_055_744.0;

/// The nearest integer to a number below `2^51` in absolute value, in a time that does not depend on it.
pub(crate) fn round(x: f64) -> f64 {
    // the function of the standard library may branch on the value
    x + ROUND - ROUND
}

/// The coefficients of a polynomial, in words: all the lowest ones, then those that count `2^32` times, and so on.
/// The highest words are below `2^50` in absolute value, and the others below `2^32`.
#[derive(Clone)]
pub(super) struct Integers {
    n: usize,
    words: Zeroizing<Vec<f64>>,
}

impl Integers {
    /// Coefficients below `2^31` in absolute value.
    pub(super) fn small(values: impl Iterator<Item = i64>, n: usize) -> Self {
        let mut words = Zeroizing::new(vec![0.0; n]);
        words.iter_mut().zip(values).for_each(|(w, x)| *w = x as f64);
        Self { n, words }
    }

    /// The nearest integers to numbers below `2^100` in absolute value.
    pub(super) fn rounded(x: &[f64]) -> Self {
        const WORD: f64 = 4_294_967_296.0;
        let n = x.len();
        let mut words = Zeroizing::new(vec![0.0; WORDS * n]);
        let (low, rest) = words.split_at_mut(n);
        let (middle, high) = rest.split_at_mut(n);
        for (((&x, low), middle), high) in x.iter().zip(low).zip(middle).zip(high) {
            // the differences are exact
            *high = round(x / (WORD * WORD));
            let x = x - *high * (WORD * WORD);
            *middle = round(x / WORD);
            *low = round(x - *middle * WORD);
        }
        Self { n, words }
    }

    /// Adds small integers.
    pub(super) fn add(&mut self, x: &Integers) {
        self.words.iter_mut().zip(&x.words[..x.n]).for_each(|(w, x)| *w += x);
    }

    fn get(&self, i: usize) -> i128 {
        self.words.chunks_exact(self.n).rev().fold(0, |sum, words| (sum << 32) + i128::from(words[i] as i64))
    }
}

/// What turns a transformed polynomial `e` into the encryption `e - a s`, or `e - a s + P t` in some rows.
pub(super) struct Masks<'a> {
    pub(super) a: &'a [u64],
    pub(super) s: &'a [u64],
    pub(super) plain: Option<(Range<usize>, &'a [u64])>,
}

impl Context {
    /// Writes the transform of `x` in every row of `out`, with the masks. Nothing else of `x` is left in memory.
    pub(super) fn transform(&self, x: &Integers, masks: Option<&Masks>, out: &mut [u64]) {
        self.transform_for(|row| row, x, masks, out);
    }

    /// [`Context::transform`] with the primes that `table` gives for each row. The rows of `a` are those of `out`, and
    /// `s` and `plain` have every prime.
    pub(super) fn transform_for(
        &self,
        table: impl Fn(usize) -> usize + Sync + Send,
        x: &Integers,
        masks: Option<&Masks>,
        out: &mut [u64],
    ) {
        let n = self.size();
        out.par_chunks_exact_mut(n).enumerate().for_each_init(
            || Zeroizing::new(vec![0.0; n]),
            |buffer, (row, out)| self.transform_row((row, table(row)), x, masks, buffer, out),
        );
    }

    /// One row of [`Context::transform_for`], with its prime. The `buffer` has the size of a row.
    pub(super) fn transform_row(
        &self,
        (row, i): (usize, usize),
        x: &Integers,
        masks: Option<&Masks>,
        buffer: &mut [f64],
        out: &mut [u64],
    ) {
        let n = self.size();
        let (table, at) = (&self.tables()[i], i * n..(i + 1) * n);
        let m = table.modulus();
        let product = masks.map(|k| [&k.a[row * n..(row + 1) * n], &k.s[at.clone()]]);
        let plain = masks.and_then(|k| k.plain.as_ref()).filter(|(rows, _)| rows.contains(&i));
        let plain = plain.map(|(_, t)| (&t[at], self.special_product()[i]));
        if let Some(vector) = table.vector() {
            run(Transform {
                table: vector,
                words: &x.words,
                powers: std::array::from_fn(|k| m.pow(2, 32 * k as u64)),
                x: buffer,
                product,
                plain: plain.map(|(t, factor)| (t, factor.w)),
                out,
            });
            return;
        }
        out.iter_mut().enumerate().for_each(|(j, r)| *r = self.wide(i).reduce_signed(x.get(j)));
        table.forward(out);
        if let Some([a, s]) = product {
            out.iter_mut().zip(a).zip(s).for_each(|((x, &a), &s)| *x = m.sub(*x, m.mul(a, s)));
        }
        if let Some((t, factor)) = plain {
            out.iter_mut().zip(t).for_each(|(x, &t)| *x = m.add(*x, m.mul_factor(t, factor)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ckks::chain::Shape;

    #[test]
    fn words_hold_the_nearest_integers() {
        let x = [0.0, 0.4, -0.6, 1e9, -4_294_967_296.0, 2_147_483_648.0, 1.25e17, -9.87e29, 1.2e30];
        let integers = Integers::rounded(&x);
        for (i, x) in x.into_iter().enumerate() {
            assert_eq!(integers.get(i), x.round() as i128);
        }
    }

    #[test]
    fn vectors_and_integers_agree() {
        for scale_bits in [30, 50] {
            let shape = Shape { n: 1 << 10, depth: 3, scale_bits, base_bits: 60, special: 2, special_bits: 50 };
            let c = Context::new(shape, None).unwrap();
            let mut slow = Context::from_chain(c.chain().clone());
            slow.without_vectors();
            let coefficients: Vec<f64> = (0..1024).map(|i| f64::from(i - 500) * 1.234_567e27).collect();
            let mut x = Integers::rounded(&coefficients);
            x.add(&Integers::small((0..1024).map(|i| i % 41 - 20), 1024));
            let count = c.tables().len();
            let row = |i: usize, k: u64| {
                let q = c.tables()[i / 1024].modulus().value();
                (i as u64).wrapping_mul(k) % q
            };
            let [a, s, t]: [Vec<u64>; 3] = [0x9e37_79b9_7f4a_7c15, 0xd1b5_4a32_d192_ed03, 0xaaaa_5555_3333_1111]
                .map(|k| (0..count * 1024).map(|i| row(i, k)).collect());
            for plain in [None, Some((1..3, &t[..]))] {
                let masks = Masks { a: &a, s: &s, plain };
                for masks in [None, Some(&masks)] {
                    let [mut fast_rows, mut slow_rows] = [(); 2].map(|()| vec![1; count * 1024]);
                    c.transform(&x, masks, &mut fast_rows);
                    slow.transform(&x, masks, &mut slow_rows);
                    assert!(fast_rows == slow_rows);
                }
            }
        }
    }
}
