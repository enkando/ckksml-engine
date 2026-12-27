//! Many short vectors in one ciphertext.
//!
//! The models often need vectors that repeat `period` values in all the slots. Such a vector is a polynomial in
//! `X^gap`, with `gap = slots / period`, so the other coefficients are free. The client puts vector `j` in the
//! coefficients of `X^(j gap / m) X^(gap i)`, for up to `m <= gap` vectors, and sends one ciphertext.
//!
//! The server separates them (as Angel, Chen, Laine and Setty, IEEE S&P 2018, do with the bits of a query). A rotation
//! by `slots / 2^k` keeps the coefficients of some powers of `X` and negates those halfway between them, so the sum of a
//! ciphertext and its rotation has twice the even vectors, and the difference twice the odd ones. A product with a power
//! of `X` is exact, so nothing here takes a level. The vectors are encrypted at `1 / m` of the scale, which the `log2 m`
//! doublings give back.

use rayon::prelude::*;
use zeroize::Zeroizing;

use super::cipher::{Ciphertext, Error};
use super::context::Context;
use super::embedding::Embedding;
use super::integers::Integers;
use super::keys::{EvaluationKeys, Secret};
use super::memory::Rows;
use crate::modulus::Factor;
use crate::ntt::Ntt;

impl Context {
    /// Vectors of `period` values that fit in one ciphertext; 0 if the slots cannot repeat them.
    pub fn packed_vectors(&self, period: usize) -> usize {
        if period.is_power_of_two() && period <= self.slots() { self.slots() / period } else { 0 }
    }

    /// The rotations that separate `count` vectors of `period` values.
    pub fn unpacking_steps(&self, period: usize, count: usize) -> Vec<usize> {
        let most = count.min(self.packed_vectors(period)).max(1).next_power_of_two();
        (0..most.trailing_zeros()).map(|k| period << k).collect()
    }

    /// Encrypts vectors of the same length, a power of two, in as few ciphertexts as possible. [`Context::unpack`] gives
    /// one ciphertext for each vector, which repeats it in all the slots.
    ///
    /// # Panics
    /// If the vectors do not have the same length, or the slots cannot repeat them.
    pub fn encrypt_packed(&self, secret: &Secret, vectors: &[&[f64]]) -> Vec<Ciphertext> {
        let period = vectors.first().map_or(1, |v| v.len());
        let most = self.packed_vectors(period);
        assert!(most > 0 && vectors.iter().all(|v| v.len() == period), "vectors that the slots cannot repeat");
        let small = Embedding::new(2 * period);
        let group = |vectors: &[&[f64]]| {
            let places = vectors.len().next_power_of_two();
            let (gap, scale) = (self.slots() / period, self.scale(self.top()) / places as f64);
            let mut x = Zeroizing::new(vec![0.0; self.size()]);
            for (j, v) in vectors.iter().enumerate() {
                let coefficients = Zeroizing::new(small.coefficients(v, scale));
                for (i, &c) in coefficients.iter().enumerate() {
                    x[i * gap + j * (gap / places)] = c;
                }
            }
            self.encrypt_integers(secret, Integers::rounded(&x))
        };
        vectors.par_chunks(most).map(group).collect()
    }

    /// Separates the `count` vectors of `period` values that [`Context::encrypt_packed`] encrypted.
    pub fn unpack(
        &self,
        keys: &EvaluationKeys,
        packed: &[Ciphertext],
        period: usize,
        count: usize,
    ) -> Result<Vec<Ciphertext>, Error> {
        let most = self.packed_vectors(period);
        if most == 0 || count.div_ceil(most) != packed.len() {
            return Err(Error::OtherPacking);
        }
        let separate = |(i, x): (usize, &Ciphertext)| {
            let count = (count - i * most).min(most);
            let places = count.next_power_of_two();
            let first = self.slots() / period / places; // the power of X between two vectors
            let shifts: Vec<_> =
                (0..places.trailing_zeros()).map(|k| self.inverse_power(first << k, self.count(x.level))).collect();
            let mut out = vec![None; count];
            self.split(keys, x.clone(), Node { index: 0, stage: 0, places, period }, &shifts, &mut out)?;
            Ok(out.into_iter().map(|x| x.expect("every place is reached")).collect::<Vec<_>>())
        };
        let parts: Result<Vec<_>, Error> = packed.par_iter().enumerate().map(separate).collect();
        Ok(parts?.into_iter().flatten().collect())
    }

    /// Separates the vectors of `x`, which are `node.index` plus the multiples of `2^stage`. `out` has the place of the
    /// first one, of the next, and so on.
    fn split(
        &self,
        keys: &EvaluationKeys,
        x: Ciphertext,
        node: Node,
        shifts: &[Vec<Vec<Factor>>],
        out: &mut [Option<Ciphertext>],
    ) -> Result<(), Error> {
        let Some(shift) = shifts.get(node.stage) else {
            out[0] = Some(x);
            return Ok(());
        };
        let next = |index| Node { index, stage: node.stage + 1, ..node };
        if out.len() == 1 {
            // nothing halfway: the sum with the rotation would only double it
            return self.split(keys, self.add(&x, &x)?, next(node.index), shifts, out);
        }
        let (even, odd) = self.halves(keys, x, (node.period * node.places) >> (node.stage + 1), shift)?;
        // the even vectors first, then the odd ones; back in order at the end
        let evens = out.len().div_ceil(2);
        let mut parts = vec![None; out.len()];
        let (a, b) = parts.split_at_mut(evens);
        let (left, right) = rayon::join(
            || self.split(keys, even, next(node.index), shifts, a),
            || self.split(keys, odd, next(node.index + (1 << node.stage)), shifts, b),
        );
        left.and(right)?;
        for (i, part) in parts.into_iter().enumerate() {
            out[if i < evens { 2 * i } else { 2 * (i - evens) + 1 }] = part;
        }
        Ok(())
    }

    /// The sum of `x` and its rotation by `k` slots, and their difference times `shift`. One pass over the memory, which
    /// is slower than the arithmetic.
    fn halves(
        &self,
        keys: &EvaluationKeys,
        x: Ciphertext,
        k: usize,
        shift: &[Vec<Factor>],
    ) -> Result<(Ciphertext, Ciphertext), Error> {
        let rotation = keys.rotations.get(&k).ok_or(Error::NoRotation(k))?;
        let (n, level, rotated) = (self.size(), x.level, self.before_rotation(&x, rotation));
        let half = |mut x: Rows, rotated: Rows| {
            let mut odd = Rows::unspecified(x.len());
            self.for_row_pairs(&mut x, &mut odd, |i, x, odd| {
                let (m, rotated) = (self.tables()[i].modulus(), &rotated[i * n..(i + 1) * n]);
                for (((x, odd), &j), &shift) in x.iter_mut().zip(odd).zip(&rotation.order).zip(&shift[i]) {
                    let r = rotated[j as usize];
                    *odd = m.mul_factor(m.sub(*x, r), shift);
                    *x = m.add(*x, r);
                }
            });
            (x, odd)
        };
        let ([r0, r1], Ciphertext { c0, c1, .. }) = (rotated, x);
        let ((even0, odd0), (even1, odd1)) = rayon::join(|| half(c0, r0), || half(c1, r1));
        let ciphertext = |c0, c1| Ciphertext { level, c0, c1, seed: None };
        Ok((ciphertext(even0, even1), ciphertext(odd0, odd1)))
    }

    /// The transform of `X^-power`, for each of the first `count` primes.
    fn inverse_power(&self, power: usize, count: usize) -> Vec<Vec<Factor>> {
        let n = self.size();
        let mut x = vec![0.0; n];
        x[n - power] = -1.0; // X^n = -1
        let mut out = Rows::unspecified(count * n);
        self.transform(&Integers::rounded(&x), None, &mut out);
        let row = |(row, table): (&[u64], &Ntt)| row.iter().map(|&w| table.modulus().public_factor(w)).collect();
        out.chunks_exact(n).zip(self.tables()).map(row).collect()
    }
}

/// Where a ciphertext is in the tree of the separations.
#[derive(Clone, Copy)]
struct Node {
    index: usize,
    stage: usize,
    places: usize,
    period: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ckks::chain::Shape;

    fn context() -> Context {
        Context::new(Shape { n: 1 << 11, depth: 2, scale_bits: 40, base_bits: 60, special: 2, special_bits: 50 }, None)
            .unwrap()
    }

    fn vectors(period: usize, count: usize) -> Vec<Vec<f64>> {
        (0..count).map(|j| (0..period).map(|i| ((3 * i + 7 * j) as f64 * 0.31).sin()).collect()).collect()
    }

    #[test]
    fn separated_vectors_fill_the_slots() {
        let c = context();
        let s = Secret::random(&c);
        for (period, count) in [(1, 1), (1, 120), (1, 1024), (1, 1500), (8, 3), (8, 128), (8, 130), (256, 9), (1024, 2)]
        {
            let keys = EvaluationKeys::new(&c, &s, &c.unpacking_steps(period, count));
            let x = vectors(period, count);
            let packed = c.encrypt_packed(&s, &x.iter().map(Vec::as_slice).collect::<Vec<_>>());
            assert_eq!(packed.len(), count.div_ceil(1024 / period));
            let separated = c.unpack(&keys, &packed, period, count).unwrap();
            assert_eq!(separated.len(), count);
            for (x, got) in x.iter().zip(&separated).step_by(count.div_ceil(20)) {
                assert_eq!(got.level(), c.top());
                let got = c.decrypt(&s, got);
                let error = got.iter().enumerate().map(|(i, g)| (g - x[i % period]).abs()).fold(0.0, f64::max);
                assert!(error < 2e-6, "{period} x {count}: error {error:e}");
            }
        }
    }

    #[test]
    fn what_is_not_possible_is_refused() {
        let c = context();
        let s = Secret::random(&c);
        assert_eq!((c.packed_vectors(3), c.packed_vectors(2048), c.packed_vectors(1024)), (0, 0, 1));
        let x = vectors(8, 4);
        let packed = c.encrypt_packed(&s, &x.iter().map(Vec::as_slice).collect::<Vec<_>>());
        let keys = EvaluationKeys::new(&c, &s, &[8]);
        assert_eq!(c.unpack(&keys, &packed, 8, 4).err(), Some(Error::NoRotation(16)));
        assert_eq!(c.unpack(&keys, &packed, 8, 129).err(), Some(Error::OtherPacking));
        assert_eq!(c.unpack(&keys, &packed, 3, 4).err(), Some(Error::OtherPacking));
        assert_eq!(c.unpack(&keys, &packed, 8, 0).err(), Some(Error::OtherPacking));
    }
}
