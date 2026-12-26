//! Parameter limits for a target security level.
//!
//! The limits are those of the Homomorphic Encryption Security Standard (2018) for a uniform ternary secret, errors of
//! standard deviation 3.19 and classical attacks. The standard stops at 2^15 coefficients; the rows for 2^16 and 2^17
//! are the ones that OpenFHE uses.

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
    (11, [54, 37, 29]),
    (12, [109, 75, 58]),
    (13, [218, 152, 118]),
    (14, [438, 305, 237]),
    (15, [881, 611, 476]),
    (16, [1747, 1199, 929]),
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
        assert_eq!(Security::default().max_modulus_bits(1 << 12), Some(109));
        assert_eq!(Security::Bits256.max_modulus_bits(1 << 13), Some(118));
        assert_eq!(Security::Bits128.max_modulus_bits(1000), None);
    }
}
