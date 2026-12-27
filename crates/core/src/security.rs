//! Parameter limits for a target security level.
//!
//! Each limit is the largest modulus for which every attack that the lattice estimator knows costs at least the target,
//! for a uniform ternary secret, errors of standard deviation 3.19 and classical attacks. `ci/security.py` checks them.
//! They are a few bits below those of the Homomorphic Encryption Security Standard (2018), which today give 125 to 127
//! bits instead of 128, 186 to 190 instead of 192 and 242 to 249 instead of 256.

/// Security against classical attacks, in bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Security {
    /// 128 bits.
    #[default]
    Bits128,
    /// 192 bits.
    Bits192,
    /// 256 bits.
    Bits256,
}

/// `(log2 n, limits for 128, 192 and 256 bits)`.
const LIMITS: [(u32, [u32; 3]); 7] = [
    (11, [53, 36, 27]),
    (12, [106, 73, 56]),
    (13, [214, 147, 114]),
    (14, [430, 297, 230]),
    (15, [868, 596, 462]),
    (16, [1746, 1199, 929]),
    (17, [3523, 2411, 1866]),
];

impl Security {
    /// Largest size in bits of the whole modulus for polynomials with `n` coefficients, or `None` when the engine does
    /// not use that `n`.
    pub fn max_modulus_bits(self, n: usize) -> Option<u32> {
        let row = LIMITS.iter().find(|(log_n, _)| n == 1 << log_n)?;
        Some(row.1[self as usize])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_grow_with_the_ring_and_shrink_with_the_level() {
        for w in LIMITS.windows(2) {
            assert!(w[0].0 + 1 == w[1].0 && (0..3).all(|i| w[0].1[i] < w[1].1[i] && w[1].1[i] < 3 * w[0].1[i]));
        }
        assert!(LIMITS.iter().all(|(_, l)| l[0] > l[1] && l[1] > l[2]));
        assert_eq!(Security::default().max_modulus_bits(1 << 12), Some(106));
        assert_eq!(Security::Bits256.max_modulus_bits(1 << 13), Some(114));
        assert_eq!(Security::Bits128.max_modulus_bits(1000), None);
    }
}
