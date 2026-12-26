//! The canonical embedding: real vectors as polynomials whose products multiply the vectors entry by entry.
//!
//! Slot `j` of a polynomial `m` is its value at `exp(i pi 5^j / n)`. A real vector has `n / 2` slots, and the map
//! `X -> X^(5^k)` rotates them by `k` positions.

use std::f64::consts::PI;

use zeroize::{DefaultIsZeroes, Zeroizing};

#[derive(Clone, Copy, Debug, Default)]
struct Complex {
    re: f64,
    im: f64,
}

impl DefaultIsZeroes for Complex {}

impl Complex {
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self { re: self.re + o.re, im: self.im + o.im }
    }

    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self { re: self.re - o.re, im: self.im - o.im }
    }

    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Self { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re }
    }
}

/// Tables of the embedding for one ring.
#[derive(Clone, Debug)]
pub struct Embedding {
    slots: usize,
    /// Factors of the layers with blocks of 2, 4, 8, ... values, one after the other.
    factors: Vec<Complex>,
}

impl Embedding {
    /// Tables for polynomials with `n` coefficients.
    pub fn new(n: usize) -> Self {
        let slots = n / 2;
        let mut factors = Vec::with_capacity(slots);
        let mut half = 1;
        while half < slots {
            let order = 8 * half; // the factors of this layer are roots of this order
            let mut power = 1;
            for _ in 0..half {
                let angle = 2.0 * PI * power as f64 / order as f64;
                factors.push(Complex { re: angle.cos(), im: angle.sin() });
                power = power * 5 % order;
            }
            half *= 2;
        }
        Self { slots, factors }
    }

    fn reorder(values: &mut [Complex]) {
        let shift = usize::BITS - values.len().trailing_zeros();
        for i in 0..values.len() {
            let j = i.reverse_bits().checked_shr(shift).unwrap_or(0);
            if i < j {
                values.swap(i, j);
            }
        }
    }

    /// The real coefficients of the polynomial with these slots, times `scale`. Missing slots are zero.
    pub fn coefficients(&self, slots: &[f64], scale: f64) -> Vec<f64> {
        assert!(slots.len() <= self.slots, "too many values for the slots");
        let mut v = Zeroizing::new(vec![Complex::default(); self.slots]);
        v.iter_mut().zip(slots).for_each(|(c, &x)| c.re = x);
        let mut half = self.slots / 2;
        while half > 0 {
            let factors = &self.factors[half - 1..2 * half - 1];
            for block in v.chunks_exact_mut(2 * half) {
                let (low, high) = block.split_at_mut(half);
                for ((x, y), &w) in low.iter_mut().zip(high).zip(factors) {
                    let (a, b) = (*x, *y);
                    *x = a.add(b);
                    *y = a.sub(b).mul(Complex { re: w.re, im: -w.im });
                }
            }
            half /= 2;
        }
        Self::reorder(&mut v);
        let factor = scale / self.slots as f64;
        v.iter().map(|c| c.re * factor).chain(v.iter().map(|c| c.im * factor)).collect()
    }

    /// The real parts of the slots of a polynomial, divided by `scale`.
    pub fn slot_values(&self, coefficients: &[f64], scale: f64) -> Vec<f64> {
        assert_eq!(coefficients.len(), 2 * self.slots);
        let (re, im) = coefficients.split_at(self.slots);
        let mut v = Zeroizing::new(re.iter().zip(im).map(|(&re, &im)| Complex { re, im }).collect::<Vec<_>>());
        Self::reorder(&mut v);
        let mut half = 1;
        while half < self.slots {
            let factors = &self.factors[half - 1..2 * half - 1];
            for block in v.chunks_exact_mut(2 * half) {
                let (low, high) = block.split_at_mut(half);
                for ((x, y), &w) in low.iter_mut().zip(high).zip(factors) {
                    let (a, b) = (*x, y.mul(w));
                    *x = a.add(b);
                    *y = a.sub(b);
                }
            }
            half *= 2;
        }
        v.iter().map(|c| c.re / scale).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slow_slots(m: &[f64]) -> Vec<f64> {
        let n = m.len();
        let mut power = 1;
        let mut out = Vec::new();
        for _ in 0..n / 2 {
            out.push(m.iter().enumerate().map(|(k, c)| c * (PI * (power * k % (2 * n)) as f64 / n as f64).cos()).sum());
            power = power * 5 % (2 * n);
        }
        out
    }

    #[test]
    fn slots_are_the_values_at_the_powers_of_five() {
        for n in [4, 16, 128] {
            let e = Embedding::new(n);
            let x: Vec<f64> = (0..n / 2).map(|i| ((i * i + 1) as f64).sin()).collect();
            let m = e.coefficients(&x, 8.0);
            let (fast, slow) = (e.slot_values(&m, 8.0), slow_slots(&m));
            for ((a, b), c) in fast.iter().zip(&slow).zip(&x) {
                assert!((a - c).abs() < 1e-12 && (b / 8.0 - c).abs() < 1e-12, "n = {n}");
            }
        }
    }

    #[test]
    fn large_vectors_survive_the_round_trip() {
        let e = Embedding::new(1 << 15);
        let x: Vec<f64> = (0..1 << 14).map(|i| (i as f64 * 0.7).cos() * 100.0).collect();
        let back = e.slot_values(&e.coefficients(&x, 1e12), 1e12);
        assert!(back.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-11));
    }
}
