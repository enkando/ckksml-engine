//! Negacyclic number-theoretic transform: products in `Z_q[X] / (X^n + 1)`.
//!
//! The forward transform takes coefficients in natural order and gives evaluations in bit-reversed order; the inverse
//! takes them back. Products of transformed polynomials are slot by slot, so the order never has to be undone.
//! The sequence of operations depends only on `n`, never on the values. There are two versions with the same results:
//! integers, and floating-point vectors when the processor has fused multiply-add.

use zeroize::Zeroizing;

use crate::modulus::{Factor, Modulus, reduce_once};
use crate::simd::{self, Factors, Kernel, LANES, Lanes, Prime, Sink};

/// Transform tables for one modulus and one ring size.
#[derive(Clone, Debug)]
pub struct Ntt {
    modulus: Modulus,
    /// `psi^bitrev(i)`, with `psi` of order `2n`.
    roots: Vec<Factor>,
    /// Inverses of `roots`.
    inverse_roots: Vec<Factor>,
    n_inverse: Factor,
    vector: Option<Vector>,
}

impl Ntt {
    /// Tables for polynomials with `n` coefficients, a power of two with `2n` dividing `q - 1`.
    pub fn new(modulus: Modulus, n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 2, "the ring size must be a power of two");
        let psi = modulus.root_of_unity(2 * n as u64);
        let shift = usize::BITS - n.trailing_zeros();
        let table = |root: u64| {
            let mut out = vec![Factor::default(); n];
            let mut power = 1;
            for i in 0..n {
                out[i.reverse_bits() >> shift] = modulus.public_factor(power);
                power = modulus.mul(power, root);
            }
            out
        };
        let n_inverse = modulus.inv(n as u64);
        let (roots, inverse_roots) = (table(psi), table(modulus.inv(psi)));
        let vector = (simd::instructions().is_some() && n >= Vector::MIN_SIZE).then(|| Vector {
            modulus,
            q: Prime::new(modulus.value()),
            roots: Factors::new(roots.iter().map(|f| f.w), Prime::new(modulus.value())),
            last: Vector::blocks(&roots, modulus),
            inverse_roots: Factors::new(inverse_roots.iter().map(|f| f.w), Prime::new(modulus.value())),
            first: Vector::blocks(&inverse_roots, modulus),
            n_inverse,
        });
        Self { modulus, roots, inverse_roots, n_inverse: modulus.factor(n_inverse), vector }
    }

    /// The modulus of the tables.
    pub fn modulus(&self) -> Modulus {
        self.modulus
    }

    /// Number of coefficients.
    pub fn size(&self) -> usize {
        self.roots.len()
    }

    /// Coefficients to evaluations, in place. Input and output are canonical.
    pub fn forward(&self, a: &mut [u64]) {
        assert_eq!(a.len(), self.size());
        match &self.vector {
            Some(v) => simd::run(Forward(v, a, &mut Zeroizing::new(vec![0.0; a.len()]))),
            None => self.forward_integers(a),
        }
    }

    /// The version with vectors, when the processor can run it.
    pub(crate) fn vector(&self) -> Option<&Vector> {
        self.vector.as_ref()
    }

    /// Goes back to integers, to test them.
    #[cfg(test)]
    pub(crate) fn without_vectors(&mut self) {
        self.vector = None;
    }

    fn forward_integers(&self, a: &mut [u64]) {
        let (q, two_q) = (self.modulus.value(), 2 * self.modulus.value());
        let (mut blocks, mut half) = (1, a.len() / 2);
        while half > 0 {
            // values stay below 4q between layers
            for (block, &w) in a.chunks_exact_mut(2 * half).zip(&self.roots[blocks..]) {
                let (low, high) = block.split_at_mut(half);
                for (x, y) in low.iter_mut().zip(high) {
                    let u = reduce_once(*x, two_q);
                    let v = self.modulus.mul_lazy(*y, w);
                    *x = u + v;
                    *y = u + two_q - v;
                }
            }
            blocks *= 2;
            half /= 2;
        }
        a.iter_mut().for_each(|x| *x = reduce_once(reduce_once(*x, two_q), q));
    }

    /// Evaluations to coefficients, in place. Input and output are canonical.
    pub fn inverse(&self, a: &mut [u64]) {
        assert_eq!(a.len(), self.size());
        match &self.vector {
            Some(v) => simd::run(Inverse(v, a, &mut Zeroizing::new(vec![0.0; a.len()]), 1)),
            None => self.inverse_integers(a),
        }
    }

    fn inverse_integers(&self, a: &mut [u64]) {
        let two_q = 2 * self.modulus.value();
        let (mut blocks, mut half) = (a.len() / 2, 1);
        while blocks > 0 {
            // values stay below 2q between layers
            for (block, &w) in a.chunks_exact_mut(2 * half).zip(&self.inverse_roots[blocks..]) {
                let (low, high) = block.split_at_mut(half);
                for (x, y) in low.iter_mut().zip(high) {
                    let (u, v) = (*x, *y);
                    *x = reduce_once(u + v, two_q);
                    *y = self.modulus.mul_lazy(u + two_q - v, w);
                }
            }
            blocks /= 2;
            half *= 2;
        }
        a.iter_mut().for_each(|x| *x = self.modulus.mul_factor(*x, self.n_inverse));
    }
}

/// Tables of the version with vectors.
#[derive(Clone, Debug)]
pub(crate) struct Vector {
    modulus: Modulus,
    q: Prime,
    roots: Factors,
    /// Factors of the last three layers of the transform, see [`Vector::blocks`].
    last: Vec<Block>,
    inverse_roots: Factors,
    /// Factors of the first three layers of the inverse.
    first: Vec<Block>,
    n_inverse: u64,
}

/// Factors for [`LANES`] groups of 8 consecutive values: one for the layer that pairs values 4 positions apart, two for
/// 2 positions and four for neighbours, for each group.
type Block = [([f64; LANES], [f64; LANES]); 7];

impl Vector {
    const MIN_SIZE: usize = 8 * LANES;

    fn blocks(roots: &[Factor], modulus: Modulus) -> Vec<Block> {
        let (groups, q) = (roots.len() / 8, Prime::new(modulus.value()));
        let block = |b: usize| {
            std::array::from_fn(|k| {
                // factor k is number `k + 1 - width` of the `width` factors that a group has in its layer
                let width = [1, 2, 2, 4, 4, 4, 4][k];
                let w = std::array::from_fn(|i| {
                    q.centered(roots[width * groups + width * (b * LANES + i) + k + 1 - width].w)
                });
                (w, w.map(|w: f64| w / q.q))
            })
        };
        (0..groups / LANES).map(block).collect()
    }
}

impl Vector {
    /// Transforms values of at most q in absolute value. `sink` receives consecutive blocks of the result, with their
    /// number; its values are at most `3 * 2^50` in absolute value.
    #[inline(always)]
    pub(crate) fn forward<L: Lanes>(&self, x: &mut [f64], mut sink: impl Sink<[L; 8]>) {
        // A pair of layers adds up to 1.9 q to the values, or takes them from 3.8 q to 2.2 q when it reduces them. So it is
        // enough to reduce in every other pair, and small primes need no reduction.
        let (n, q) = (x.len(), self.q.splat::<L>());
        let small = self.is_small();
        let mut reduce = false;
        let (mut blocks, mut size) = (1, n);
        if (n / 8).trailing_zeros() % 2 == 1 {
            let w = self.roots.one(1);
            let (low, high) = x.split_at_mut(n / 2);
            for (a, b) in low.as_chunks_mut().0.iter_mut().zip(high.as_chunks_mut().0) {
                let (u, t) = (L::load(a), L::load(b).mul_factor(w, q));
                u.add(t).store(a);
                u.sub(t).store(b);
            }
            (blocks, size) = (2, n / 2);
        }
        while size > 8 {
            // two layers at once
            for (i, block) in x.chunks_exact_mut(size).enumerate() {
                let w1 = self.roots.one(blocks + i);
                let w2 = self.roots.one(2 * (blocks + i));
                let w3 = self.roots.one(2 * (blocks + i) + 1);
                let (low, high) = block.split_at_mut(size / 2);
                let ((x0, x1), (x2, x3)) = (low.split_at_mut(size / 4), high.split_at_mut(size / 4));
                let low = x0.as_chunks_mut().0.iter_mut().zip(x1.as_chunks_mut().0);
                let high = x2.as_chunks_mut().0.iter_mut().zip(x3.as_chunks_mut().0);
                for ((x0, x1), (x2, x3)) in low.zip(high) {
                    let (mut a0, mut a1) = (L::load(x0), L::load(x1));
                    if reduce {
                        (a0, a1) = (a0.reduce(q), a1.reduce(q));
                    }
                    let (t2, t3) = (L::load(x2).mul_factor(w1, q), L::load(x3).mul_factor(w1, q));
                    let (b0, b2) = (a0.add(t2), a0.sub(t2));
                    let (b1, b3) = (a1.add(t3).mul_factor(w2, q), a1.sub(t3).mul_factor(w3, q));
                    b0.add(b1).store(x0);
                    b0.sub(b1).store(x1);
                    b2.add(b3).store(x2);
                    b2.sub(b3).store(x3);
                }
            }
            blocks *= 4;
            size /= 4;
            reduce = !reduce && !small;
        }
        for (b, (x, w)) in x.as_chunks::<8>().0.as_chunks::<LANES>().0.iter().zip(&self.last).enumerate() {
            let w = w.map(|(w, quotient)| (L::load(&w), L::load(&quotient)));
            let mut x = L::transposed(x.map(|x| L::load(&x)));
            for j in 0..4 {
                let u = if small { x[j] } else { x[j].reduce(q) };
                let t = x[j + 4].mul_factor(w[0], q);
                (x[j], x[j + 4]) = (u.add(t), u.sub(t));
            }
            for j in [0, 1, 4, 5] {
                let w = w[1 + j / 4];
                let (u, t) = (x[j], x[j + 2].mul_factor(w, q));
                (x[j], x[j + 2]) = (u.add(t), u.sub(t));
            }
            for j in [0, 2, 4, 6] {
                let w = w[3 + j / 2];
                let (u, t) = (x[j], x[j + 1].mul_factor(w, q));
                (x[j], x[j + 1]) = (u.add(t), u.sub(t));
            }
            sink.put(b, L::transposed(x));
        }
    }

    /// Whether the values can grow to 256 times the prime.
    fn is_small(&self) -> bool {
        self.modulus.value() < 1 << 44
    }

    /// Inverse of the transform times `scale` / `n`, for values of at most 1.2 q in absolute value. `sink` receives
    /// consecutive vectors of the result, with their number; its values are at most 0.75 q.
    #[inline(always)]
    pub(crate) fn inverse<L: Lanes>(&self, x: &mut [f64], scale: u64, mut sink: impl Sink<L>) {
        // Values are at most q before each pair of layers, or 8 q for small primes: these skip the reductions of the first
        // three layers. A pair makes sums of at most 4 times as much, which the second layer reduces.
        let small = self.is_small();
        let (n, q) = (x.len(), self.q.splat::<L>());
        for (group, w) in x.as_chunks_mut::<8>().0.as_chunks_mut::<LANES>().0.iter_mut().zip(&self.first) {
            let w = w.map(|(w, quotient)| (L::load(&w), L::load(&quotient)));
            let mut x = L::transposed(group.map(|x| L::load(&x)));
            for j in [0, 2, 4, 6] {
                (x[j], x[j + 1]) = pair(q, x[j], x[j + 1], w[3 + j / 2], !small);
            }
            for j in [0, 1, 4, 5] {
                (x[j], x[j + 2]) = pair(q, x[j], x[j + 2], w[1 + j / 4], !small);
            }
            for j in 0..4 {
                (x[j], x[j + 4]) = pair(q, x[j], x[j + 4], w[0], !small);
            }
            for (x, out) in L::transposed(x).into_iter().zip(group) {
                x.store(out);
            }
        }
        let (mut blocks, mut size) = (n / 8, 8);
        while blocks >= 4 {
            // two layers at once
            for (i, block) in x.chunks_exact_mut(4 * size).enumerate() {
                let w1 = self.inverse_roots.one(blocks / 4 + i);
                let w2 = self.inverse_roots.one(blocks / 2 + 2 * i);
                let w3 = self.inverse_roots.one(blocks / 2 + 2 * i + 1);
                let (low, high) = block.split_at_mut(2 * size);
                let ((x0, x1), (x2, x3)) = (low.split_at_mut(size), high.split_at_mut(size));
                let low = x0.as_chunks_mut().0.iter_mut().zip(x1.as_chunks_mut().0);
                let high = x2.as_chunks_mut().0.iter_mut().zip(x3.as_chunks_mut().0);
                for ((x0, x1), (x2, x3)) in low.zip(high) {
                    let (b0, b1) = pair(q, L::load(x0), L::load(x1), w2, false);
                    let (b2, b3) = pair(q, L::load(x2), L::load(x3), w3, false);
                    let ((c0, c2), (c1, c3)) = (pair(q, b0, b2, w1, true), pair(q, b1, b3, w1, !small));
                    c0.store(x0);
                    c1.store(x1);
                    c2.store(x2);
                    c3.store(x3);
                }
            }
            blocks /= 4;
            size *= 4;
        }
        if blocks == 2 {
            let w = self.inverse_roots.one(1);
            let (low, high) = x.split_at_mut(n / 2);
            for (a, b) in low.as_chunks_mut().0.iter_mut().zip(high.as_chunks_mut().0) {
                let (u, t) = pair(q, L::load(a), L::load(b), w, true);
                u.store(a);
                t.store(b);
            }
        }
        let scale = self.q.factor(self.modulus.mul(scale, self.n_inverse));
        for (i, x) in x.as_chunks().0.iter().enumerate() {
            sink.put(i, L::load(x).mul_factor(scale, q));
        }
    }

    /// The prime.
    #[inline(always)]
    pub(crate) fn prime(&self) -> Prime {
        self.q
    }
}

/// A butterfly of the inverse.
#[inline(always)]
fn pair<L: Lanes>(q: Prime<L>, u: L, t: L, w: (L, L), reduce: bool) -> (L, L) {
    let sum = u.add(t);
    (if reduce { sum.reduce(q) } else { sum }, u.sub(t).mul_factor(w, q))
}

struct Forward<'a>(&'a Vector, &'a mut [u64], &'a mut [f64]);

impl Kernel for Forward<'_> {
    #[inline(always)]
    fn call<L: Lanes>(self) {
        load::<L>(self.2, self.1);
        self.0.forward::<L>(self.2, Residues(self.0.q, self.1));
    }
}

struct Inverse<'a>(&'a Vector, &'a mut [u64], &'a mut [f64], u64);

impl Kernel for Inverse<'_> {
    #[inline(always)]
    fn call<L: Lanes>(self) {
        load::<L>(self.2, self.1);
        self.0.inverse::<L>(self.2, self.3, Residues(self.0.q, self.1));
    }
}

/// Residues as floating-point numbers.
#[inline(always)]
pub(crate) fn load<L: Lanes>(x: &mut [f64], residues: &[u64]) {
    for (x, residues) in x.as_chunks_mut().0.iter_mut().zip(residues.as_chunks().0) {
        L::from_residues(residues).store(x);
    }
}

/// Writes canonical residues.
struct Residues<'a>(Prime, &'a mut [u64]);

impl<L: Lanes> Sink<L> for Residues<'_> {
    #[inline(always)]
    fn put(&mut self, i: usize, x: L) {
        x.canonical(self.0.splat()).to_residues(&mut self.1.as_chunks_mut().0[i]);
    }
}

impl<L: Lanes> Sink<[L; 8]> for Residues<'_> {
    #[inline(always)]
    fn put(&mut self, b: usize, x: [L; 8]) {
        for (j, x) in x.into_iter().enumerate() {
            self.put(8 * b + j, x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modulus::primes;
    use crate::simd::tests::with_each_instruction_set;

    /// Repeatable values below `q`, with the extremes first.
    fn values(n: usize, q: u64, seed: u64) -> Vec<u64> {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 8) % q
        };
        [q - 1, 0, 1].into_iter().chain(std::iter::from_fn(|| Some(next()))).take(n).collect()
    }

    fn schoolbook(m: Modulus, a: &[u64], b: &[u64]) -> Vec<u64> {
        let n = a.len();
        let mut out = vec![0; n];
        for (i, &x) in a.iter().enumerate() {
            for (j, &y) in b.iter().enumerate() {
                let p = m.mul(x, y);
                let k = (i + j) % n;
                out[k] = if i + j < n { m.add(out[k], p) } else { m.sub(out[k], p) };
            }
        }
        out
    }

    #[test]
    fn products_match_the_schoolbook_method() {
        for (n, bits) in [(2, 20), (8, 30), (64, 40), (256, 50)] {
            let m = Modulus::new(primes(bits, 2 * n as u64, 1)[0]);
            let ntt = Ntt::new(m, n);
            let (mut a, mut b) = (values(n, m.value(), 1), values(n, m.value(), 2));
            let expected = schoolbook(m, &a, &b);
            ntt.forward(&mut a);
            ntt.forward(&mut b);
            let mut c: Vec<u64> = a.iter().zip(&b).map(|(&x, &y)| m.mul(x, y)).collect();
            ntt.inverse(&mut c);
            assert_eq!(c, expected, "n = {n}");
        }
    }

    #[test]
    fn the_inverse_undoes_the_transform() {
        for log_n in 1..=14 {
            let n = 1 << log_n;
            let m = Modulus::new(primes(50, 2 * n as u64, 1)[0]);
            let ntt = Ntt::new(m, n);
            for original in [values(n, m.value(), 3), vec![m.value() - 1; n], vec![0; n]] {
                let mut a = original.clone();
                ntt.forward(&mut a);
                assert!(a.iter().all(|&x| x < m.value()));
                ntt.inverse(&mut a);
                assert_eq!(a, original, "n = {n}");
            }
        }
    }

    #[test]
    fn vectors_and_integers_agree() {
        with_each_instruction_set(|| {
            for log_n in 6..=13 {
                for bits in [22, 40, 50] {
                    let (n, m) = (1 << log_n, Modulus::new(primes(bits, 2 << log_n, 1)[0]));
                    let ntt = Ntt::new(m, n);
                    for original in [values(n, m.value(), 7), vec![m.value() - 1; n]] {
                        let (mut a, mut b) = (original.clone(), original.clone());
                        ntt.forward(&mut a);
                        ntt.forward_integers(&mut b);
                        assert_eq!(a, b, "n = {n}");
                        ntt.inverse(&mut a);
                        ntt.inverse_integers(&mut b);
                        assert_eq!(a, b, "n = {n}");
                    }
                }
            }
        });
    }

    #[test]
    fn evaluations_are_at_the_odd_powers_of_the_root() {
        let (n, m) = (16_usize, Modulus::new(primes(30, 32, 1)[0]));
        let (ntt, psi) = (Ntt::new(m, n), m.root_of_unity(32));
        let a = values(n, m.value(), 5);
        let mut transformed = a.clone();
        ntt.forward(&mut transformed);
        for (i, &got) in transformed.iter().enumerate() {
            let point = m.pow(psi, 2 * (i.reverse_bits() >> (usize::BITS - 4)) as u64 + 1);
            let expected = a.iter().rev().fold(0, |acc, &c| m.add(m.mul(acc, point), c));
            assert_eq!(got, expected);
        }
    }
}
