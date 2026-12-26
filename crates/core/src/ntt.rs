//! Negacyclic number-theoretic transform: products in `Z_q[X] / (X^n + 1)`.
//!
//! The forward transform takes coefficients in natural order and gives evaluations in bit-reversed order; the inverse
//! takes them back. Products of transformed polynomials are slot by slot, so the order never has to be undone.
//! The sequence of operations depends only on `n`, never on the values.

use crate::modulus::{Factor, Modulus, reduce_once};

/// Transform tables for one modulus and one ring size.
#[derive(Clone, Debug)]
pub struct Ntt {
    modulus: Modulus,
    /// `psi^bitrev(i)`, with `psi` of order `2n`.
    roots: Vec<Factor>,
    /// Inverses of `roots`.
    inverse_roots: Vec<Factor>,
    n_inverse: Factor,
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
        let n_inverse = modulus.factor(modulus.inv(n as u64));
        Self { modulus, roots: table(psi), inverse_roots: table(modulus.inv(psi)), n_inverse }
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
