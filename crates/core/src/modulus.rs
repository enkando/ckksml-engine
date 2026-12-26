//! Arithmetic modulo one word-sized prime.
//!
//! Primes have at most [`MAX_BITS`] bits. That leaves room for lazy reductions in a 64-bit word, and keeps the same
//! parameters usable by the vector instructions of every processor the engine targets.

use zeroize::Zeroize;

/// Largest size of a prime, in bits.
pub const MAX_BITS: u32 = 50;

/// A prime modulus. Values are canonical (in `[0, q)`) unless a function says otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Modulus {
    q: u64,
    /// `floor(2^(2 bits) / q)`, for Barrett reduction.
    ratio: u64,
}

/// A fixed factor `w` with `floor(w * 2^64 / q)`, for fast repeated products (Shoup's method).
#[derive(Clone, Copy, Debug, Default, Zeroize)]
pub struct Factor {
    /// The factor, in `[0, q)`.
    pub w: u64,
    quotient: u64,
}

/// Reduces 128-bit integers, such as sums of products that were not reduced one by one.
#[derive(Clone, Copy, Debug)]
pub struct Wide {
    modulus: Modulus,
    /// `2^64` modulo the prime.
    word: Factor,
    one: Factor,
}

impl Wide {
    /// `x` modulo the prime, for any `x`. The time does not depend on `x`.
    #[inline(always)]
    pub fn reduce(self, x: u128) -> u64 {
        let m = self.modulus;
        // both terms are below 2q
        let sum = m.mul_lazy((x >> 64) as u64, self.word) + m.mul_lazy(x as u64, self.one);
        reduce_once(reduce_once(sum, 2 * m.q), m.q)
    }

    /// `x` modulo the prime, for `|x| < 2^70 q`. The time does not depend on `x`.
    #[inline(always)]
    pub fn reduce_signed(self, x: i128) -> u64 {
        self.reduce((x + (i128::from(self.modulus.q) << 70)) as u128)
    }
}

/// `x - q` when `x >= q`, else `x`, without a branch. Needs `x < 2^63` and `q < 2^63`.
#[inline(always)]
pub(crate) fn reduce_once(x: u64, q: u64) -> u64 {
    x.min(x.wrapping_sub(q))
}

impl Modulus {
    /// The modulus `q`, an odd prime of at most [`MAX_BITS`] bits.
    pub fn new(q: u64) -> Self {
        assert!(q > 2 && q >> MAX_BITS == 0 && is_prime(q), "{q} is not a prime of at most {MAX_BITS} bits");
        let bits = 64 - q.leading_zeros();
        Self { q, ratio: ((1_u128 << (2 * bits)) / u128::from(q)) as u64 }
    }

    /// The prime.
    #[inline(always)]
    pub fn value(self) -> u64 {
        self.q
    }

    /// Bits of the prime.
    pub fn bits(self) -> u32 {
        64 - self.q.leading_zeros()
    }

    /// `a + b`.
    #[inline(always)]
    pub fn add(self, a: u64, b: u64) -> u64 {
        reduce_once(a + b, self.q)
    }

    /// `a - b`.
    #[inline(always)]
    pub fn sub(self, a: u64, b: u64) -> u64 {
        reduce_once(a + self.q - b, self.q)
    }

    /// `-a`.
    #[inline(always)]
    pub fn neg(self, a: u64) -> u64 {
        reduce_once(self.q - a, self.q)
    }

    /// `a * b` (Barrett's method). The time does not depend on the values.
    #[inline(always)]
    pub fn mul(self, a: u64, b: u64) -> u64 {
        debug_assert!(a < self.q && b < self.q);
        let (x, bits) = (u128::from(a) * u128::from(b), self.bits());
        let high = (x >> (bits - 1)) as u64;
        let estimate = (u128::from(high) * u128::from(self.ratio)) >> (bits + 1);
        let rest = (x as u64).wrapping_sub((estimate as u64).wrapping_mul(self.q)); // below 3q
        reduce_once(reduce_once(rest, 2 * self.q), self.q)
    }

    /// The residue of any signed integer. Only for public values.
    pub fn from_integer(self, x: i128) -> u64 {
        x.rem_euclid(i128::from(self.q)) as u64
    }

    /// `a^e`, for public values.
    pub fn pow(self, a: u64, mut e: u64) -> u64 {
        let (mut base, mut out) = (a % self.q, 1);
        while e > 0 {
            if e & 1 == 1 {
                out = self.mul(out, base);
            }
            base = self.mul(base, base);
            e >>= 1;
        }
        out
    }

    /// The inverse of `a != 0`, for public values.
    pub fn inv(self, a: u64) -> u64 {
        assert!(!a.is_multiple_of(self.q), "zero has no inverse");
        self.pow(a, self.q - 2)
    }

    /// Prepares `w` for [`Modulus::mul_lazy`]. The time does not depend on `w`.
    pub fn factor(self, w: u64) -> Factor {
        debug_assert!(w < self.q);
        // long division of w * 2^64 by q, one bit at a time and without branches
        let (mut rest, mut quotient) = (w, 0_u64);
        for _ in 0..64 {
            rest <<= 1;
            let below = rest.wrapping_sub(self.q) >> 63; // 1 when rest < q
            rest = reduce_once(rest, self.q);
            quotient = (quotient << 1) | (1 - below);
        }
        Factor { w, quotient }
    }

    /// [`Modulus::factor`] for public values, much faster.
    pub fn public_factor(self, w: u64) -> Factor {
        debug_assert!(w < self.q);
        Factor { w, quotient: ((u128::from(w) << 64) / u128::from(self.q)) as u64 }
    }

    /// `x * f.w` in `[0, 2q)`, for any `x`.
    #[inline(always)]
    pub fn mul_lazy(self, x: u64, f: Factor) -> u64 {
        let estimate = ((u128::from(x) * u128::from(f.quotient)) >> 64) as u64;
        x.wrapping_mul(f.w).wrapping_sub(estimate.wrapping_mul(self.q))
    }

    /// `x * f.w`, for any `x`.
    #[inline(always)]
    pub fn mul_factor(self, x: u64, f: Factor) -> u64 {
        reduce_once(self.mul_lazy(x, f), self.q)
    }

    /// Prepares the reduction of sums of products.
    pub fn wide(self) -> Wide {
        let word = ((1_u128 << 64) % u128::from(self.q)) as u64;
        Wide { modulus: self, word: self.factor(word), one: self.factor(1) }
    }

    /// The residue of a signed integer with `|x| < q`, without a branch.
    #[inline(always)]
    pub fn from_signed(self, x: i64) -> u64 {
        debug_assert!(x.unsigned_abs() < self.q);
        (x + ((x >> 63) & self.q as i64)) as u64
    }

    /// An element of order `order`, a power of two that divides `q - 1`.
    pub fn root_of_unity(self, order: u64) -> u64 {
        assert!(order.is_power_of_two() && (self.q - 1).is_multiple_of(order), "no root of order {order}");
        let candidates = (2..self.q).map(|g| self.pow(g, (self.q - 1) / order));
        let mut roots = candidates.filter(|&r| self.pow(r, order / 2) == self.q - 1);
        roots.next().expect("a prime field has roots of every order that divides q - 1")
    }
}

/// The `count` largest primes of `bits` bits that are 1 modulo `step`, in decreasing order.
pub fn primes(bits: u32, step: u64, count: usize) -> Vec<u64> {
    assert!((4..=MAX_BITS).contains(&bits) && step.is_power_of_two() && step < 1 << (bits - 1));
    let (top, bottom) = (1_u64 << bits, 1_u64 << (bits - 1));
    let candidates = (1..(top - bottom) / step).map(|k| top - k * step + 1);
    let found: Vec<u64> = candidates.filter(|&q| is_prime(q)).take(count).collect();
    assert!(found.len() == count, "fewer than {count} primes of {bits} bits are 1 modulo {step}");
    found
}

/// Deterministic Miller-Rabin test for 64-bit integers.
pub fn is_prime(n: u64) -> bool {
    const BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if n < 2 {
        return false;
    }
    if let Some(p) = BASES.iter().find(|&&p| n.is_multiple_of(p)) {
        return n == *p;
    }
    let mul = |a: u64, b: u64| (u128::from(a) * u128::from(b) % u128::from(n)) as u64;
    let twos = (n - 1).trailing_zeros();
    BASES.iter().all(|&a| {
        let (mut x, mut base, mut e) = (1, a, (n - 1) >> twos);
        while e > 0 {
            if e & 1 == 1 {
                x = mul(x, base);
            }
            base = mul(base, base);
            e >>= 1;
        }
        x == 1
            || x == n - 1
            || (1..twos).any(|_| {
                x = mul(x, x);
                x == n - 1
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primality_agrees_with_trial_division() {
        let slow = |n: u64| n >= 2 && (2..).take_while(|d| d * d <= n).all(|d| !n.is_multiple_of(d));
        assert!((0..5000).all(|n| is_prime(n) == slow(n)));
        assert!(!is_prime(3_215_031_751)); // strong pseudoprime to the bases 2, 3, 5 and 7
        assert!(is_prime((1 << 61) - 1));
    }

    #[test]
    fn chosen_primes_have_the_requested_form() {
        let found = primes(50, 1 << 13, 4);
        assert!(found.windows(2).all(|w| w[0] > w[1]));
        assert!(found.iter().all(|&q| is_prime(q) && q % (1 << 13) == 1 && q >> 49 == 1));
    }

    #[test]
    fn operations_match_wide_arithmetic() {
        let m = Modulus::new(primes(50, 1 << 13, 1)[0]);
        let q = m.value();
        let samples = [0, 1, 2, q / 3, q / 2, q - 2, q - 1];
        for a in samples {
            assert_eq!(m.add(a, m.neg(a)), 0);
            for b in samples {
                assert_eq!(m.add(a, b), (a + b) % q);
                assert_eq!(m.sub(a, b), (a + q - b) % q);
                assert_eq!(u128::from(m.mul(a, b)), u128::from(a) * u128::from(b) % u128::from(q));
                let f = m.factor(b);
                assert_eq!(u128::from(f.quotient), (u128::from(b) << 64) / u128::from(q));
                assert_eq!(m.public_factor(b).quotient, f.quotient);
                assert_eq!(m.mul_factor(a, f), m.mul(a, b));
                let big = u64::MAX - a;
                assert!(m.mul_lazy(big, f) < 2 * q);
                assert_eq!(m.mul_factor(big, f), m.mul(big % q, b));
            }
        }
        assert_eq!((m.from_signed(-1), m.from_signed(0), m.from_signed(7)), (q - 1, 0, 7));
        assert_eq!(m.mul(m.inv(12345), 12345), 1);
        assert_eq!(m.from_integer(-(i128::from(q) << 40) - 5), q - 5);
        assert_eq!(m.wide().reduce_signed(-(i128::from(q) << 40) - 5), q - 5);
        assert_eq!(m.wide().reduce_signed((i128::from(q) << 40) + 7), 7);
    }

    #[test]
    fn products_are_reduced_for_every_size_of_prime() {
        for bits in 15..=MAX_BITS {
            for q in primes(bits, 1 << 8, 2) {
                let m = Modulus::new(q);
                for (a, b) in [(q - 1, q - 1), (q - 1, q / 2 + 1), (q / 3, 2 * (q / 3)), (1, q - 1)] {
                    assert_eq!(u128::from(m.mul(a, b)), u128::from(a) * u128::from(b) % u128::from(q), "q = {q}");
                }
            }
        }
    }

    #[test]
    fn wide_reduction_matches_the_remainder() {
        for bits in [20, 50] {
            let m = Modulus::new(primes(bits, 1 << 13, 1)[0]);
            let q = u128::from(m.value());
            for x in [0, 1, q - 1, q, 2 * q, q * q - 1, 1 << 64, (1 << 64) - 1, u128::MAX, u128::MAX / 3] {
                assert_eq!(u128::from(m.wide().reduce(x)), x % q);
            }
        }
    }

    #[test]
    fn roots_have_the_exact_order() {
        let m = Modulus::new(primes(40, 1 << 13, 1)[0]);
        assert_eq!(m.pow(m.root_of_unity(1 << 13), 1 << 12), m.value() - 1);
    }

    #[test]
    #[should_panic(expected = "not a prime")]
    fn composite_moduli_are_refused() {
        Modulus::new((1 << 20) + 1);
    }
}
