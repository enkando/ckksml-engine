//! Arithmetic modulo primes of at most 50 bits with floating-point vectors.
//!
//! A product of two residues does not fit in a double, but its rounded value and its rounding error do, and a fused
//! multiply-add gives both. The loops here are plain Rust over blocks of [`LANES`] values, compiled once more for each
//! instruction set that [`run`] can choose, so there are no intrinsics. Every value is an integer below `2^53` in
//! absolute value, and the operations take the same time whatever the values.
//!
//! This is the only module of the crate with `unsafe` code: the calls of functions compiled for instructions that were
//! just detected.

/// Values processed together.
pub(crate) const LANES: usize = 8;

/// A computation that [`run`] compiles for each instruction set. `call` must be `#[inline(always)]`.
pub(crate) trait Kernel {
    /// The computation.
    fn call(self);
}

/// Runs the kernel with the best instructions of the processor. `false` when it has no fused multiply-add: nothing was
/// computed, and integer arithmetic is faster.
#[inline]
#[allow(unsafe_code)]
pub(crate) fn run(kernel: impl Kernel) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn avx2(kernel: impl Kernel) {
            kernel.call();
        }
        if available() {
            // SAFETY: the processor has the instructions.
            unsafe { avx2(kernel) };
            return true;
        }
        false
    }
    #[cfg(target_arch = "aarch64")]
    {
        kernel.call();
        true
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = kernel;
        false
    }
}

/// Whether [`run`] computes.
#[inline]
pub(crate) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        cfg!(target_arch = "aarch64")
    }
}

/// Values of consecutive positions.
#[derive(Clone, Copy, Debug)]
#[repr(align(64))]
pub(crate) struct Lanes([f64; LANES]);

/// `2^52`: added to an integer below it, the sum has the integer in its lowest bits.
const SHIFT: f64 = 4_503_599_627_370_496.0;

impl Lanes {
    #[inline(always)]
    pub(crate) fn splat(x: f64) -> Self {
        Self([x; LANES])
    }

    #[inline(always)]
    pub(crate) fn from_array(x: [f64; LANES]) -> Self {
        Self(x)
    }

    #[inline(always)]
    pub(crate) fn load(x: &[f64; LANES]) -> Self {
        Self(*x)
    }

    /// Canonical residues.
    #[inline(always)]
    pub(crate) fn from_residues(x: &[u64; LANES]) -> Self {
        Self(std::array::from_fn(|i| f64::from_bits(x[i] | SHIFT.to_bits()) - SHIFT))
    }

    /// Integers in `[0, 2^52)` as words.
    #[inline(always)]
    pub(crate) fn to_residues(self) -> [u64; LANES] {
        std::array::from_fn(|i| (self.0[i] + SHIFT).to_bits() ^ SHIFT.to_bits())
    }

    #[inline(always)]
    pub(crate) fn to_array(self) -> [f64; LANES] {
        self.0
    }

    #[inline(always)]
    pub(crate) fn add(self, o: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + o.0[i]))
    }

    #[inline(always)]
    pub(crate) fn sub(self, o: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] - o.0[i]))
    }

    /// The value modulo `q` nearest to zero, or next to it.
    #[inline(always)]
    pub(crate) fn reduce(self, q: Prime) -> Self {
        Self(std::array::from_fn(|i| {
            let x = self.0[i];
            (x * q.inverse).round_ties_even().mul_add(-q.q, x)
        }))
    }

    /// The value modulo `q` in `[0, q)`.
    #[inline(always)]
    pub(crate) fn canonical(self, q: Prime) -> Self {
        Self(std::array::from_fn(|i| {
            let x = self.0[i];
            let x = (x * q.inverse).floor().mul_add(-q.q, x); // in [-1, q], because of the rounding of the product
            let x = if x < 0.0 { x + q.q } else { x };
            if x >= q.q { x - q.q } else { x }
        }))
    }

    /// `self * w` modulo `q`, with `quotient = w / q`. For `|self| <= m q` and `0 <= w < q`, with `m <= 8`, the result
    /// is below `(1/2 + m/4) q` in absolute value.
    #[inline(always)]
    pub(crate) fn mul_factor(self, w: Self, quotient: Self, q: Prime) -> Self {
        Self(std::array::from_fn(|i| {
            let (x, w) = (self.0[i], w.0[i]);
            let high = x * w;
            let low = x.mul_add(w, -high);
            let times = (x * quotient.0[i]).round_ties_even();
            times.mul_add(-q.q, high) + low
        }))
    }

    /// `self * o` modulo `q`, with the bounds of [`Lanes::mul_factor`].
    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn mul(self, o: Self, q: Prime) -> Self {
        Self(std::array::from_fn(|i| {
            let (x, y) = (self.0[i], o.0[i]);
            let high = x * y;
            let low = x.mul_add(y, -high);
            let times = (high * q.inverse).round_ties_even();
            times.mul_add(-q.q, high) + low
        }))
    }
}

/// A prime and its rounded inverse.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Prime {
    pub(crate) q: f64,
    pub(crate) inverse: f64,
}

impl Prime {
    pub(crate) fn new(q: u64) -> Self {
        Self { q: q as f64, inverse: 1.0 / q as f64 }
    }
}

/// Factors for [`Lanes::mul_factor`], and their quotients by the prime.
#[derive(Clone, Debug, Default)]
pub(crate) struct Factors {
    pub(crate) w: Vec<f64>,
    pub(crate) quotient: Vec<f64>,
}

impl Factors {
    pub(crate) fn new(w: impl Iterator<Item = u64>, q: Prime) -> Self {
        let w: Vec<f64> = w.map(|w| w as f64).collect();
        Self { quotient: w.iter().map(|w| w / q.q).collect(), w }
    }

    /// Factor number `i`, in every lane.
    #[inline(always)]
    pub(crate) fn one(&self, i: usize) -> (Lanes, Lanes) {
        (Lanes::splat(self.w[i]), Lanes::splat(self.quotient[i]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modulus::{Modulus, primes};

    struct Products<'a>(&'a mut [u64], &'a [u64], u64);

    impl Kernel for Products<'_> {
        #[inline(always)]
        fn call(self) {
            let q = Prime::new(self.2);
            for (x, y) in self.0.as_chunks_mut().0.iter_mut().zip(self.1.as_chunks().0) {
                let (a, b) = (Lanes::from_residues(x), Lanes::from_residues(y));
                let by_factor = a.mul_factor(b, Lanes::from_array(b.to_array().map(|w| w / q.q)), q);
                let seven = a.sub(Lanes::splat(8.0 * q.q)); // as large as an operand can be
                let same = seven.mul(b, q).canonical(q).to_residues();
                assert_eq!(by_factor.canonical(q).to_residues(), same);
                assert!(seven.mul(b, q).to_array().iter().all(|r| r.abs() <= 2.5 * q.q));
                *x = same;
            }
        }
    }

    #[test]
    fn products_match_the_integers() {
        for bits in [20, 35, 49, 50] {
            let q = primes(bits, 1 << 10, 1)[0];
            let m = Modulus::new(q);
            let mut values = vec![0, 1, q - 1, q - 2, q / 2, q / 2 + 1, q / 3, 2];
            values.extend((0..1016_u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) % q));
            for turn in [0, 1, 5] {
                let mut other = values.clone();
                other.rotate_left(turn);
                let expected: Vec<u64> = values.iter().zip(&other).map(|(&a, &b)| m.mul(a, b)).collect();
                let mut got = values.clone();
                if run(Products(&mut got, &other, q)) {
                    assert_eq!(got, expected, "q = {q}");
                }
            }
        }
    }
}
