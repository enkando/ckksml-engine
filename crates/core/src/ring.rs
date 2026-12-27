//! The ring `Z_Q[X] / (X^n + 1)`, with `Q` a product of one or two primes, and secret keys over it.

use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::modulus::{Factor, MAX_BITS, Modulus, primes, reduce_once};
use crate::ntt::Ntt;
use crate::sample::Seed;
use crate::security::Security;

/// Tables for one ring.
#[derive(Clone, Debug)]
pub struct Ring {
    tables: Vec<Ntt>,
    /// Inverse of the first prime modulo the second.
    lift: Option<Factor>,
    /// The whole modulus.
    modulus: i128,
}

impl Ring {
    /// The ring with `n` coefficients and `count` primes (1 or 2) of [`MAX_BITS`] bits, or `None` when it does not reach
    /// the security level.
    pub fn new(n: usize, count: usize, security: Security) -> Option<Self> {
        assert!((1..=2).contains(&count), "rings have one or two primes");
        if security.max_modulus_bits(n)? < MAX_BITS * count as u32 {
            return None;
        }
        let moduli: Vec<Modulus> = primes(MAX_BITS, 2 * n as u64, count).into_iter().map(Modulus::new).collect();
        let lift = (count == 2).then(|| moduli[1].factor(moduli[1].inv(moduli[0].value() % moduli[1].value())));
        let modulus = moduli.iter().map(|m| i128::from(m.value())).product();
        Some(Self { tables: moduli.into_iter().map(|m| Ntt::new(m, n)).collect(), lift, modulus })
    }

    /// Number of coefficients.
    pub fn size(&self) -> usize {
        self.tables[0].size()
    }

    /// The transform tables, one for each prime.
    pub fn tables(&self) -> &[Ntt] {
        &self.tables
    }

    /// The whole modulus.
    pub fn modulus(&self) -> i128 {
        self.modulus
    }

    /// The integer in `[-Q/2, Q/2)` with these residues, one for each prime.
    pub fn center(&self, residues: &[u64]) -> i128 {
        let mut x = i128::from(residues[0]);
        if let Some(lift) = self.lift {
            let (q0, m1) = (self.tables[0].modulus().value(), self.tables[1].modulus());
            // both primes have the same number of bits, so one subtraction reduces
            let digit = m1.mul_factor(m1.sub(residues[1], reduce_once(residues[0], m1.value())), lift);
            x += i128::from(q0) * i128::from(digit);
        }
        let q = self.modulus;
        // subtracts q when 2x >= q, without a branch
        x - (q & !((2 * x - q) >> 127))
    }
}

/// `x` as a double, for `|x| < 2^126`, within one unit in the last place. The conversion of the compiler is a routine of
/// its library, and nothing says that its time does not depend on the value.
pub(crate) fn to_double(x: i128) -> f64 {
    const PART: u32 = 42;
    let part = |i: u32| ((x >> (i * PART)) as i64 & ((1 << PART) - 1)) as f64;
    let unit = (1_u64 << PART) as f64;
    // the highest part has the sign
    (((x >> (2 * PART)) as i64 as f64) * unit + part(1)) * unit + part(0)
}

/// A secret key: a uniform ternary polynomial. Erased from memory when dropped.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct SecretKey {
    /// The whole key comes from these bytes, which are all that is stored.
    seed: Seed,
    /// Transformed coefficients, for each prime.
    transformed: Vec<Vec<Factor>>,
}

impl SecretKey {
    /// A new key, from the randomness of the operating system.
    pub fn random(ring: &Ring) -> Self {
        Self::from_seed(ring, Seed::random())
    }

    /// The seed, as secret as the key.
    pub fn seed(&self) -> &Seed {
        &self.seed
    }

    /// The key of a stored seed.
    pub fn from_seed(ring: &Ring, seed: Seed) -> Self {
        let mut sampler = seed.sampler(0);
        let s: Zeroizing<Vec<i64>> = Zeroizing::new((0..ring.size()).map(|_| sampler.ternary()).collect());
        let transform = |table: &Ntt| {
            let mut a = Zeroizing::new(s.iter().map(|&c| table.modulus().from_signed(c)).collect::<Vec<u64>>());
            table.forward(&mut a);
            a.iter().map(|&x| table.modulus().factor(x)).collect()
        };
        let transformed = ring.tables.iter().map(transform).collect();
        Self { seed, transformed }
    }

    /// Replaces the evaluations of `a` modulo prime number `prime` by the coefficients of `a * s`.
    pub fn multiply(&self, ring: &Ring, prime: usize, a: &mut [u64]) {
        let table = &ring.tables[prime];
        for (x, &s) in a.iter_mut().zip(&self.transformed[prime]) {
            *x = table.modulus().mul_factor(*x, s);
        }
        table.inverse(a);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_integers_become_the_nearest_doubles() {
        for bits in 0..126 {
            for x in [1_i128 << bits, (1 << bits) - 1, (1 << bits) + 12_345, 0x5a5a_1234_9876_fedc_i128 % (1 << bits)] {
                for x in [x, -x] {
                    let (got, exact) = (to_double(x), x as f64);
                    assert!((got - exact).abs() <= exact.abs() * f64::EPSILON, "{x}");
                }
            }
        }
    }

    #[test]
    fn insecure_rings_are_refused() {
        assert!(Ring::new(1 << 11, 1, Security::Bits128).is_some());
        assert!(Ring::new(1 << 11, 2, Security::Bits128).is_none());
        assert!(Ring::new(1 << 12, 2, Security::Bits128).is_some());
        assert!(Ring::new(1 << 12, 2, Security::Bits192).is_none());
        assert!(Ring::new(1 << 10, 1, Security::Bits128).is_none());
    }

    #[test]
    fn residues_give_back_the_centered_integer() {
        for (n, count) in [(1 << 11, 1), (1 << 12, 2)] {
            let ring = Ring::new(n, count, Security::Bits128).unwrap();
            let q = ring.modulus();
            for x in [0, 1, -1, 12_345, -(q / 2), q / 2 - 1, q / 2, q / 3, -(q / 3)] {
                let r: Vec<u64> =
                    ring.tables().iter().map(|t| x.rem_euclid(i128::from(t.modulus().value())) as u64).collect();
                assert_eq!(ring.center(&r), if 2 * x >= q { x - q } else { x });
            }
        }
    }

    #[test]
    fn keys_are_ternary_and_multiply_as_polynomials() {
        let ring = Ring::new(1 << 12, 2, Security::Bits128).unwrap();
        let key = SecretKey::random(&ring);
        let mut seen = [0; 3];
        let per_prime: Vec<Vec<u64>> = (0..2)
            .map(|p| {
                let mut one = vec![1; ring.size()]; // the constant 1
                key.multiply(&ring, p, &mut one);
                one
            })
            .collect();
        for (&a, &b) in per_prime[0].iter().zip(&per_prime[1]) {
            let s = ring.center(&[a, b]);
            seen[usize::try_from(s + 1).expect("ternary")] += 1;
        }
        assert!(seen.iter().all(|&c| c > 1000));
    }
}
