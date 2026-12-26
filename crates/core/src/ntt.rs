//! Negacyclic number-theoretic transform: products in `Z_q[X] / (X^n + 1)`.
//!
//! The forward transform takes coefficients in natural order and gives evaluations in bit-reversed order; the inverse
//! takes them back. Products of transformed polynomials are slot by slot, so the order never has to be undone.
//! The sequence of operations depends only on `n`, never on the values. There are two versions with the same results:
//! integers, and floating-point vectors when the processor has fused multiply-add.

use crate::modulus::{Factor, Modulus, reduce_once};
use crate::simd::{self, Factors, Kernel, LANES, Lanes, Prime};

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
        let vector = (simd::available() && n >= Vector::MIN_SIZE).then(|| Vector {
            q: Prime::new(modulus.value()),
            roots: Factors::new(roots.iter().map(|f| f.w), Prime::new(modulus.value())),
            last: Vector::blocks(&roots, modulus),
            inverse_roots: Factors::new(inverse_roots.iter().map(|f| f.w), Prime::new(modulus.value())),
            first: Vector::blocks(&inverse_roots, modulus),
            n_inverse: n_inverse as f64,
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
            Some(v) => drop(simd::run(Forward(v, a, &mut vec![0.0; a.len()]))),
            None => self.forward_integers(a),
        }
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
            Some(v) => drop(simd::run(Inverse(v, a, &mut vec![0.0; a.len()]))),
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
struct Vector {
    q: Prime,
    roots: Factors,
    /// Factors of the last three layers of the transform, see [`Vector::blocks`].
    last: Vec<Block>,
    inverse_roots: Factors,
    /// Factors of the first three layers of the inverse.
    first: Vec<Block>,
    n_inverse: f64,
}

/// Factors for [`LANES`] groups of 8 consecutive values: one for the layer that pairs values 4 positions apart, two for
/// 2 positions and four for neighbours, for each group.
type Block = [(Lanes, Lanes); 7];

/// Values of [`LANES`] groups of 8 consecutive positions, by position in the group.
type Groups = [Lanes; 8];

impl Vector {
    const MIN_SIZE: usize = 8 * LANES;

    fn blocks(roots: &[Factor], modulus: Modulus) -> Vec<Block> {
        let (groups, q) = (roots.len() / 8, modulus.value() as f64);
        let block = |b: usize| {
            std::array::from_fn(|k| {
                // factor k is number `k + 1 - width` of the `width` factors that a group has in its layer
                let width = [1, 2, 2, 4, 4, 4, 4][k];
                let w =
                    std::array::from_fn(|i| roots[width * groups + width * (b * LANES + i) + k + 1 - width].w as f64);
                (Lanes::from_array(w), Lanes::from_array(w.map(|w: f64| w / q)))
            })
        };
        (0..groups / LANES).map(block).collect()
    }
}

#[inline(always)]
fn transposed(x: [[f64; 8]; LANES]) -> Groups {
    std::array::from_fn(|j| Lanes::from_array(std::array::from_fn(|i| x[i][j])))
}

#[inline(always)]
fn restored(x: [[u64; LANES]; 8], out: &mut [u64; 8 * LANES]) {
    for (i, group) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        *group = std::array::from_fn(|j| x[j][i]);
    }
}

struct Forward<'a>(&'a Vector, &'a mut [u64], &'a mut [f64]);

impl Kernel for Forward<'_> {
    /// Values are at most 2.6 q in absolute value before each pair of layers.
    #[inline(always)]
    fn call(self) {
        let Self(v, a, x) = self;
        let (n, q) = (a.len(), v.q);
        for (x, a) in x.as_chunks_mut().0.iter_mut().zip(a.as_chunks().0) {
            *x = Lanes::from_residues(a).to_array();
        }
        let (mut blocks, mut size) = (1, n);
        if (n / 8).trailing_zeros() % 2 == 1 {
            let (w, quotient) = v.roots.one(1);
            let (low, high) = x.split_at_mut(n / 2);
            for (a, b) in low.as_chunks_mut().0.iter_mut().zip(high.as_chunks_mut().0) {
                let (u, t) = (Lanes::load(a), Lanes::load(b).mul_factor(w, quotient, q));
                (*a, *b) = (u.add(t).to_array(), u.sub(t).to_array());
            }
            (blocks, size) = (2, n / 2);
        }
        while size > 8 {
            // two layers at once
            for (i, block) in x.chunks_exact_mut(size).enumerate() {
                let (w1, q1) = v.roots.one(blocks + i);
                let (w2, q2) = v.roots.one(2 * (blocks + i));
                let (w3, q3) = v.roots.one(2 * (blocks + i) + 1);
                let (low, high) = block.split_at_mut(size / 2);
                let ((x0, x1), (x2, x3)) = (low.split_at_mut(size / 4), high.split_at_mut(size / 4));
                let low = x0.as_chunks_mut().0.iter_mut().zip(x1.as_chunks_mut().0);
                let high = x2.as_chunks_mut().0.iter_mut().zip(x3.as_chunks_mut().0);
                for ((x0, x1), (x2, x3)) in low.zip(high) {
                    let (a0, a1) = (Lanes::load(x0).reduce(q), Lanes::load(x1).reduce(q));
                    let (t2, t3) = (Lanes::load(x2).mul_factor(w1, q1, q), Lanes::load(x3).mul_factor(w1, q1, q));
                    let (b0, b2) = (a0.add(t2), a0.sub(t2));
                    let (b1, b3) = (a1.add(t3).mul_factor(w2, q2, q), a1.sub(t3).mul_factor(w3, q3, q));
                    (*x0, *x1) = (b0.add(b1).to_array(), b0.sub(b1).to_array());
                    (*x2, *x3) = (b2.add(b3).to_array(), b2.sub(b3).to_array());
                }
            }
            blocks *= 4;
            size /= 4;
        }
        for ((x, out), w) in x.as_chunks::<8>().0.as_chunks::<LANES>().0.iter().zip(a.as_chunks_mut().0).zip(&v.last) {
            let mut x = transposed(*x);
            for j in 0..4 {
                let (u, t) = (x[j].reduce(q), x[j + 4].mul_factor(w[0].0, w[0].1, q));
                (x[j], x[j + 4]) = (u.add(t), u.sub(t));
            }
            for j in [0, 1, 4, 5] {
                let w = w[1 + j / 4];
                let (u, t) = (x[j], x[j + 2].mul_factor(w.0, w.1, q));
                (x[j], x[j + 2]) = (u.add(t), u.sub(t));
            }
            for j in [0, 2, 4, 6] {
                let w = w[3 + j / 2];
                let (u, t) = (x[j], x[j + 1].mul_factor(w.0, w.1, q));
                (x[j], x[j + 1]) = (u.add(t), u.sub(t));
            }
            restored(x.map(|x| x.canonical(q).to_residues()), out);
        }
    }
}

struct Inverse<'a>(&'a Vector, &'a mut [u64], &'a mut [f64]);

impl Kernel for Inverse<'_> {
    /// Values are at most q in absolute value between layers.
    #[inline(always)]
    fn call(self) {
        let Self(v, a, x) = self;
        let (n, q) = (a.len(), v.q);
        let pair = |u: Lanes, t: Lanes, (w, quotient): (Lanes, Lanes)| {
            (u.add(t).reduce(q), u.sub(t).mul_factor(w, quotient, q))
        };
        let groups = a.as_chunks::<8>().0.as_chunks::<LANES>().0.iter();
        for ((a, out), w) in groups.zip(x.as_chunks_mut::<8>().0.as_chunks_mut::<LANES>().0).zip(&v.first) {
            let mut x = transposed(a.map(|group| Lanes::from_residues(&group).to_array()));
            for j in [0, 2, 4, 6] {
                (x[j], x[j + 1]) = pair(x[j], x[j + 1], w[3 + j / 2]);
            }
            for j in [0, 1, 4, 5] {
                (x[j], x[j + 2]) = pair(x[j], x[j + 2], w[1 + j / 4]);
            }
            for j in 0..4 {
                (x[j], x[j + 4]) = pair(x[j], x[j + 4], w[0]);
            }
            let x = x.map(Lanes::to_array);
            for (i, group) in out.iter_mut().enumerate() {
                *group = std::array::from_fn(|j| x[j][i]);
            }
        }
        let (mut blocks, mut size) = (n / 8, 8);
        while blocks >= 4 {
            // two layers at once
            for (i, block) in x.chunks_exact_mut(4 * size).enumerate() {
                let w1 = v.inverse_roots.one(blocks / 4 + i);
                let w2 = v.inverse_roots.one(blocks / 2 + 2 * i);
                let w3 = v.inverse_roots.one(blocks / 2 + 2 * i + 1);
                let (low, high) = block.split_at_mut(2 * size);
                let ((x0, x1), (x2, x3)) = (low.split_at_mut(size), high.split_at_mut(size));
                let low = x0.as_chunks_mut().0.iter_mut().zip(x1.as_chunks_mut().0);
                let high = x2.as_chunks_mut().0.iter_mut().zip(x3.as_chunks_mut().0);
                for ((x0, x1), (x2, x3)) in low.zip(high) {
                    let (b0, b1) = pair(Lanes::load(x0), Lanes::load(x1), w2);
                    let (b2, b3) = pair(Lanes::load(x2), Lanes::load(x3), w3);
                    let ((c0, c2), (c1, c3)) = (pair(b0, b2, w1), pair(b1, b3, w1));
                    (*x0, *x1) = (c0.to_array(), c1.to_array());
                    (*x2, *x3) = (c2.to_array(), c3.to_array());
                }
            }
            blocks /= 4;
            size *= 4;
        }
        if blocks == 2 {
            let w = v.inverse_roots.one(1);
            let (low, high) = x.split_at_mut(n / 2);
            for (a, b) in low.as_chunks_mut().0.iter_mut().zip(high.as_chunks_mut().0) {
                let (u, t) = pair(Lanes::load(a), Lanes::load(b), w);
                (*a, *b) = (u.to_array(), t.to_array());
            }
        }
        let (scale, quotient) = (Lanes::splat(v.n_inverse), Lanes::splat(v.n_inverse / q.q));
        for (x, a) in x.as_chunks().0.iter().zip(a.as_chunks_mut().0) {
            *a = Lanes::load(x).mul_factor(scale, quotient, q).canonical(q).to_residues();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modulus::primes;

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
