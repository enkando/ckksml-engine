//! The primes of a computation, the scale of each level and the digits of key switching.
//!
//! A ciphertext at level `l` is modulo the base primes and the first `l` level primes, and each product consumes one
//! level. The scale of level `l - 1` is `scale(l)^2 / q_l`, so ciphertexts of one level always have the same scale and
//! additions are exact. Each prime is the one nearest to the scale of its level, which keeps the scales close to the
//! requested one.

use crate::modulus::{MAX_BITS, is_prime};
use crate::security::Security;

/// Smallest and largest sizes of the scale, in bits.
pub const SCALE_BITS: std::ops::RangeInclusive<u32> = 20..=MAX_BITS;

/// The numbers that define the parameters: two sides that agree on them compute the same primes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Coefficients of the ring.
    pub n: usize,
    /// Products that can follow one another.
    pub depth: usize,
    /// Bits of the scale.
    pub scale_bits: u32,
    /// Bits of the modulus that is left after every level is consumed.
    pub base_bits: u32,
    /// Primes that only the evaluation keys use.
    pub special: usize,
    /// Bits of each of these primes.
    pub special_bits: u32,
}

/// The primes and scales of a [`Shape`].
#[derive(Clone, Debug)]
pub struct Chain {
    /// The numbers that define the parameters.
    pub shape: Shape,
    /// Base primes, then the prime of each level.
    pub primes: Vec<u64>,
    /// Number of base primes.
    pub base: usize,
    /// Primes of the evaluation keys.
    pub special: Vec<u64>,
    /// Scale of each level.
    pub scales: Vec<f64>,
    /// End of each digit of key switching, as a number of primes.
    pub digits: Vec<usize>,
}

fn log2(primes: &[u64]) -> f64 {
    primes.iter().map(|&q| (q as f64).log2()).sum()
}

impl Chain {
    /// The chain of `shape`, or `None` when the ring does not have enough primes of the requested sizes.
    pub fn new(shape: Shape) -> Option<Self> {
        let Shape { n, depth, scale_bits, base_bits, special, special_bits } = shape;
        let valid = n.is_power_of_two()
            && (1 << 10..=1 << 17).contains(&n)
            && SCALE_BITS.contains(&scale_bits)
            && (scale_bits + 1..=2 * MAX_BITS).contains(&base_bits)
            && (1..=64).contains(&special)
            && SCALE_BITS.contains(&special_bits)
            && depth <= 128;
        if !valid {
            return None;
        }
        let step = 2 * n as u64;
        let mut used = Vec::new();
        let below = |bits: u32, used: &mut Vec<u64>| {
            let top = 1_u64 << bits;
            let mut found = (1..top / step).map(|k| top - k * step + 1);
            let q = found.find(|q| q >> (bits - 1) == 1 && !used.contains(q) && is_prime(*q))?;
            used.push(q);
            Some(q)
        };
        let special: Vec<u64> = (0..special).map(|_| below(special_bits, &mut used)).collect::<Option<_>>()?;
        let base: Vec<u64> = if base_bits <= MAX_BITS {
            vec![below(base_bits, &mut used)?]
        } else {
            vec![below(base_bits.div_ceil(2), &mut used)?, below(base_bits / 2, &mut used)?]
        };
        // primes on both sides of the scale must fit in MAX_BITS bits
        let mut scale = if scale_bits == MAX_BITS { 63.0 / 64.0 } else { 1.0 } * f64::from(scale_bits).exp2();
        let (mut scales, mut levels) = (vec![scale], Vec::new());
        for _ in 0..depth {
            let center = ((scale - 1.0) / step as f64).round() as u64;
            let near = (0..1 << 16).flat_map(|k: u64| [center.checked_add(k), center.checked_sub(k + 1)]);
            let mut candidates = near.flatten().map(|c| c * step + 1).filter(|&q| q > step && q >> MAX_BITS == 0);
            let q = candidates.find(|q| !used.contains(q) && is_prime(*q))?;
            used.push(q);
            levels.push(q);
            scale = scale * scale / q as f64;
            scales.push(scale);
        }
        let requested = f64::from(scale_bits).exp2();
        if scales.iter().any(|s| (s / requested - 1.0).abs() > 0.05) {
            return None;
        }
        levels.reverse();
        scales.reverse();
        let count = base.len();
        let primes: Vec<u64> = base.into_iter().chain(levels).collect();
        // each digit is the longest run of primes whose product is at most the product of the special primes
        let capacity = log2(&special) + 0.5;
        let (mut digits, mut size) = (Vec::new(), 0.0);
        for (i, &q) in primes.iter().enumerate() {
            let bits = log2(&[q]);
            if bits > capacity {
                return None;
            }
            if i > 0 && size + bits > capacity {
                digits.push(i);
                size = 0.0;
            }
            size += bits;
        }
        digits.push(primes.len());
        Some(Self { shape, primes, base: count, special, scales, digits })
    }

    /// Bits of the whole modulus, with the special primes.
    pub fn modulus_bits(&self) -> u32 {
        (log2(&self.primes) + log2(&self.special)).ceil() as u32
    }

    /// Whether the chain reaches `security`.
    pub fn is_secure(&self, security: Security) -> bool {
        security.max_modulus_bits(self.shape.n).is_some_and(|limit| self.modulus_bits() <= limit)
    }

    /// The secure chain with the lowest estimated cost, among the given rings. `None` as the security accepts any
    /// modulus, for tests.
    pub fn choose(
        rings: &[usize],
        depth: usize,
        scale_bits: u32,
        base_bits: u32,
        security: Option<Security>,
    ) -> Option<Self> {
        let limit = |n: usize| security.map_or(Some(u32::MAX), |level| level.max_modulus_bits(n));
        // sizes are estimated first: finding primes is much slower
        let mut options = Vec::new();
        for (&n, special) in rings.iter().flat_map(|n| (1..=64).map(move |special| (n, special))) {
            // special primes as large as the security allows: the estimate can be a few bits too low
            let shape = |special_bits| Shape { n, depth, scale_bits, base_bits, special, special_bits };
            let secure = |s: &Shape| limit(n).is_some_and(|limit| s.least_modulus_bits() <= limit);
            let sizes = SCALE_BITS.rev().map(shape).filter(secure).take(4);
            let useful = sizes.filter(|s| special <= s.count() && s.primes_per_digit() > 0);
            options.extend(useful.map(|s| (s.cost(), s)));
        }
        options.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut chains = options.into_iter().filter_map(|(_, shape)| Self::new(shape));
        chains.find(|c| limit(c.shape.n).is_some_and(|limit| c.modulus_bits() <= limit))
    }
}

impl Shape {
    /// Number of primes of the chain.
    fn count(&self) -> usize {
        self.depth + self.base_bits.div_ceil(MAX_BITS) as usize
    }

    /// A lower bound on [`Chain::modulus_bits`].
    fn least_modulus_bits(&self) -> u32 {
        let bits =
            self.base_bits as usize + self.depth * self.scale_bits as usize + self.special * self.special_bits as usize;
        // primes are at most a few percent below their nominal size, less than a tenth of a bit
        (bits - self.count() / 10 - 2) as u32
    }

    /// Primes of levels that fit in a digit of key switching.
    fn primes_per_digit(&self) -> u32 {
        self.special as u32 * self.special_bits / self.scale_bits
    }

    /// Estimated work of a program for each of its products, in word operations: a product at an average level, and
    /// the encryptions, encodings and sums that come with it.
    fn cost(&self) -> f64 {
        /// Transforms of a ciphertext that take as long as the work around a product, measured on trees and networks.
        const AROUND: f64 = 8.0;
        let (n, log_n, p) = (self.n as f64, f64::from(self.n.trailing_zeros()), self.special as f64);
        let per_digit = self.primes_per_digit().max(1);
        let at = |level: usize| {
            let q = (self.count() - self.depth + level) as f64;
            let d = (q / f64::from(per_digit)).ceil();
            // the transforms, then the conversions between primes and the products with the key
            let transforms = d * (q + p) + 2.0 * (p + q) + AROUND * q;
            transforms * log_n + q * (q + p) + 2.0 * d * (q + p) + 2.0 * p * q
        };
        let levels = self.depth.max(1);
        n * (1..=levels).map(at).sum::<f64>() / levels as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primes_are_distinct_and_scales_stay_close() {
        for (n, depth, scale_bits) in [(1 << 12, 3, 30), (1 << 14, 9, 40), (1 << 15, 14, 50), (1 << 17, 40, 40)] {
            let c = Chain::new(Shape { n, depth, scale_bits, base_bits: 60, special: 3, special_bits: 50 }).unwrap();
            let mut all = [c.primes.clone(), c.special.clone()].concat();
            assert!(all.iter().all(|&q| is_prime(q) && q % (2 * n as u64) == 1 && q >> MAX_BITS == 0));
            all.sort_unstable();
            all.dedup();
            assert_eq!((all.len(), c.base, c.scales.len()), (2 + depth + 3, 2, depth + 1));
            for l in 1..=depth {
                let expected = c.scales[l] * c.scales[l] / c.primes[c.base + l - 1] as f64;
                assert!((c.scales[l - 1] / expected - 1.0).abs() < 1e-15);
            }
            let wanted = f64::from(scale_bits).exp2();
            assert!(c.scales.iter().all(|s| (s / wanted - 1.0).abs() < 0.02), "{:?}", c.scales);
        }
    }

    #[test]
    fn digits_cover_the_primes_and_fit_the_special_modulus() {
        for (special, special_bits) in [(4, 50), (2, 43), (1, 41)] {
            let shape = Shape { n: 1 << 15, depth: 12, scale_bits: 40, base_bits: 60, special, special_bits };
            let c = Chain::new(shape).unwrap();
            assert_eq!(c.digits.last(), Some(&c.primes.len()));
            assert!(c.special.iter().all(|&q| q >> (special_bits - 1) == 1));
            let starts = std::iter::once(0).chain(c.digits.iter().copied());
            for (start, &end) in starts.zip(&c.digits) {
                assert!(end > start && log2(&c.primes[start..end]) <= log2(&c.special) + 0.5);
            }
        }
    }

    #[test]
    fn special_primes_use_the_bits_that_are_left() {
        // one special prime of 50 bits leaves room for no other: two smaller ones halve the digits
        let c = Chain::choose(&[1 << 15], 21, 35, 60, Some(Security::Bits128)).unwrap();
        assert_eq!(c.shape.special, 2);
        assert!(c.shape.special_bits < 50 && c.digits.len() <= 12, "{:?}", c.shape);
    }

    #[test]
    fn choices_are_secure() {
        let rings: Vec<usize> = (11..=17).map(|k| 1 << k).collect();
        for (depth, level) in [(1, Security::Bits128), (8, Security::Bits128), (20, Security::Bits192)] {
            let c = Chain::choose(&rings, depth, 40, 60, Some(level)).unwrap();
            assert!(c.is_secure(level));
        }
        assert!(Chain::choose(&[1 << 12], 5, 40, 60, Some(Security::Bits128)).is_none());
        assert!(Chain::choose(&[1 << 12], 5, 40, 60, None).is_some());
    }

    #[test]
    fn small_rings_are_chosen_when_they_are_faster() {
        let rings: Vec<usize> = (11..=17).map(|k| 1 << k).collect();
        // the rings that were the fastest for a tree, a network and an encrypted label
        for (depth, scale_bits, n) in [(9, 35, 1 << 14), (11, 45, 1 << 15), (21, 35, 1 << 15)] {
            let c = Chain::choose(&rings, depth, scale_bits, 60, Some(Security::Bits128)).unwrap();
            assert_eq!(c.shape.n, n, "depth {depth}");
        }
    }

    #[test]
    fn impossible_shapes_are_refused() {
        let good = Shape { n: 1 << 12, depth: 2, scale_bits: 40, base_bits: 60, special: 1, special_bits: 50 };
        assert!(Chain::new(good).is_some());
        for bad in [
            Shape { n: 3000, ..good },
            Shape { n: 1 << 18, ..good },
            Shape { scale_bits: 51, ..good },
            Shape { base_bits: 40, ..good },
            Shape { special: 0, ..good },
            Shape { special_bits: 51, ..good },
            Shape { special_bits: 35, ..good },
            Shape { depth: 1000, ..good },
        ] {
            assert!(Chain::new(bad).is_none(), "{bad:?}");
        }
    }
}
