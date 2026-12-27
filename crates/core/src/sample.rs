//! Random polynomials: uniform, ternary and discrete Gaussian, all expanded from 32-byte seeds with ChaCha20.
//!
//! Uniform polynomials are public. Ternary and Gaussian values are secret, so their samplers take the same steps
//! whatever the result.

use chacha20::ChaCha20Rng;
use chacha20::rand_core::{Rng, SeedableRng};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::modulus::Modulus;

/// Standard deviation of the errors.
pub const SIGMA: f64 = 3.19;

/// `floor(2^64 * P(|x| > k))` for `k = 0, 1, ...`, with `x` a discrete Gaussian of standard deviation [`SIGMA`].
const TAIL: [u64; 29] = [
    0xdffc0cbc9a6ad72f,
    0xa3061821f0f92694,
    0x6e6b02f44f96b50c,
    0x45455d10e113eefe,
    0x281954cf55f7bc9f,
    0x155a46deff088254,
    0x0a6efbf53cb66d16,
    0x04ab34d35b690005,
    0x01e8fdd688b6268d,
    0x00b6ac0742b5162e,
    0x003e3df10a218dcc,
    0x00135380fde1d45f,
    0x000576deccc874d6,
    0x000167eff6658f24,
    0x0000543ce3004bcf,
    0x000011ec730c7a24,
    0x00000377470de128,
    0x0000009be10ab56b,
    0x00000018df85b945,
    0x000000039a9f25c5,
    0x00000000795db467,
    0x000000000e7dd136,
    0x0000000001920399,
    0x0000000000278810,
    0x00000000000386e9,
    0x0000000000004915,
    0x000000000000055d,
    0x000000000000005b,
    0x0000000000000005,
];

/// A 32-byte seed, erased from memory when dropped.
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct Seed([u8; 32]);

impl Seed {
    /// A new seed from the operating system.
    ///
    /// # Panics
    ///
    /// When the operating system has no randomness to give: nothing can be encrypted safely then.
    pub fn random() -> Self {
        let mut bytes = [0; 32];
        getrandom::fill(&mut bytes).expect("the operating system provides randomness");
        Self(bytes)
    }

    /// The seed with these bytes, for a seed that was received.
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// The bytes. They are as secret as what the seed generates.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Another seed, number `label`. It is as public as this one.
    pub fn derived(&self, label: u64) -> Self {
        // the samplers of a seed use the other half of the streams
        let mut rng = ChaCha20Rng::from_seed(self.0);
        rng.set_stream(label | 1 << 63);
        let mut bytes = [0; 32];
        rng.fill_bytes(&mut bytes);
        Self(bytes)
    }

    /// Random values number `stream` of this seed. Different streams are independent.
    pub fn sampler(&self, stream: u64) -> Sampler {
        let mut rng = ChaCha20Rng::from_seed(self.0);
        rng.set_stream(stream);
        Sampler(rng)
    }
}

/// A source of random values, erased from memory when dropped.
pub struct Sampler(ChaCha20Rng);

impl Sampler {
    /// Uniform values modulo `m`. The same seed gives the same values on every platform.
    pub fn uniform(&mut self, m: Modulus, out: &mut [u64]) {
        let (mask, q) = (u64::MAX >> (64 - m.bits()), m.value());
        let mut bytes = [0; 2048];
        let mut filled = 0;
        while filled < out.len() {
            let wanted = (out.len() - filled).min(bytes.len() / 8);
            self.0.fill_bytes(&mut bytes[..8 * wanted]);
            for &word in bytes[..8 * wanted].as_chunks().0 {
                // a refused candidate is overwritten by the next one
                let candidate = u64::from_le_bytes(word) & mask;
                out[filled] = candidate;
                filled += usize::from(candidate < q);
            }
        }
    }

    /// A uniform value in `{-1, 0, 1}`.
    pub fn ternary(&mut self) -> i64 {
        ((u128::from(self.0.next_u64()) * 3) >> 64) as i64 - 1
    }

    /// A discrete Gaussian value of standard deviation [`SIGMA`].
    pub fn gaussian(&mut self) -> i64 {
        let (r, sign) = (self.0.next_u64(), (self.0.next_u32() & 1) as i64);
        let magnitude: i64 = TAIL.iter().map(|&t| i64::from(r < t)).sum();
        (magnitude ^ -sign) + sign
    }
}

/// Gaussian values with a large standard deviation, as sums of multiples of values of [`Sampler::gaussian`]. Each
/// multiple is small next to the deviation of the sum before it, so the sums have no gaps and are as close to a discrete
/// Gaussian as the values themselves (Micciancio and Walter, CRYPTO 2017).
pub struct WideGaussian(Vec<i64>);

impl WideGaussian {
    /// Values with standard deviation `sigma`, below `2^46`.
    pub fn new(sigma: f64) -> Self {
        assert!(sigma < 2_f64.powi(46), "the sums must be exact");
        let (mut factors, mut reached) = (vec![1], SIGMA);
        while reached < sigma {
            let wanted = ((sigma * sigma - reached * reached).sqrt() / SIGMA).round();
            let factor = wanted.min((reached / 2.0).floor());
            if factor < 1.0 {
                break;
            }
            factors.push(factor as i64);
            reached = reached.hypot(factor * SIGMA);
        }
        Self(factors)
    }

    /// `n` integers, from a seed that nobody else knows.
    pub fn values(&self, seed: &Seed, stream: u64, n: usize) -> Zeroizing<Vec<f64>> {
        let mut sampler = seed.sampler(stream);
        let mut out = Zeroizing::new(vec![0.0; n]);
        for x in out.iter_mut() {
            *x = self.0.iter().map(|factor| factor * sampler.gaussian()).sum::<i64>() as f64;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modulus::primes;

    const COUNT: usize = 400_000;

    #[test]
    fn seeds_and_generators_are_erased() {
        fn erased<T: ZeroizeOnDrop>() {}
        erased::<Seed>();
        erased::<ChaCha20Rng>();
    }

    #[test]
    fn the_tail_table_is_the_discrete_gaussian() {
        let weight = |k: i32| (-f64::from(k * k) / (2.0 * SIGMA * SIGMA)).exp();
        let total: f64 = (-60..=60).map(weight).sum();
        for (k, &t) in TAIL.iter().enumerate() {
            let expected = 2.0 * (k as i32 + 1..=60).map(weight).sum::<f64>() / total * 2_f64.powi(64);
            assert!((t as f64 - expected).abs() <= 1.0 + 1e-12 * expected, "k = {k}");
        }
        assert!(TAIL.windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn gaussian_values_have_the_right_moments() {
        let mut s = Seed::from_bytes([1; 32]).sampler(0);
        let x: Vec<f64> = (0..COUNT).map(|_| s.gaussian() as f64).collect();
        let (n, mean) = (COUNT as f64, x.iter().sum::<f64>() / COUNT as f64);
        let variance = x.iter().map(|v| v * v).sum::<f64>() / n;
        let kurtosis = x.iter().map(|v| v.powi(4)).sum::<f64>() / n / variance.powi(2);
        assert!(mean.abs() < 5.0 * SIGMA / n.sqrt());
        assert!((variance / (SIGMA * SIGMA) - 1.0).abs() < 5.0 * (2.0 / n).sqrt());
        assert!((kurtosis - 3.0).abs() < 5.0 * (24.0 / n).sqrt());
    }

    #[test]
    fn ternary_values_are_uniform() {
        let mut s = Seed::from_bytes([2; 32]).sampler(0);
        let mut seen = [0_u32; 3];
        (0..COUNT).for_each(|_| seen[(s.ternary() + 1) as usize] += 1);
        let expected = COUNT as f64 / 3.0;
        assert!(seen.iter().all(|&c| (f64::from(c) - expected).abs() < 5.0 * (expected * 2.0 / 3.0).sqrt()));
    }

    #[test]
    fn uniform_values_are_canonical_and_repeatable() {
        let m = Modulus::new(primes(50, 1 << 12, 1)[0]);
        let draw = |seed, stream| {
            let mut out = vec![0; 4096];
            Seed::from_bytes([seed; 32]).sampler(stream).uniform(m, &mut out);
            out
        };
        let a = draw(3, 0);
        assert!(a.iter().all(|&x| x < m.value()));
        let mean = a.iter().map(|&x| x as f64).sum::<f64>() / 4096.0 / m.value() as f64;
        assert!((mean - 0.5).abs() < 5.0 / (12.0_f64 * 4096.0).sqrt());
        assert_eq!(a, draw(3, 0));
        // the values below q among the words of the stream, in order
        let mut words = ChaCha20Rng::from_seed([3; 32]);
        let candidates = std::iter::from_fn(|| Some(words.next_u64() & ((1 << 50) - 1)));
        assert_eq!(a, candidates.filter(|&x| x < m.value()).take(4096).collect::<Vec<u64>>());
        assert_ne!(a, draw(3, 1));
        assert_ne!(a, draw(4, 0));
    }

    #[test]
    fn seeds_from_the_system_differ() {
        assert_ne!(Seed::random().as_bytes(), Seed::random().as_bytes());
    }

    #[test]
    fn wide_gaussians_have_the_requested_deviation_and_no_gaps() {
        for sigma in [40.0, 2_f64.powi(30)] {
            let wide = WideGaussian::new(sigma);
            let mut sampler = Seed::from_bytes([5; 32]).sampler(0);
            let values: Vec<i64> = (0..40_000).map(|_| wide.0.iter().map(|f| f * sampler.gaussian()).sum()).collect();
            let moment = |k: i32| values.iter().map(|&x| (x as f64 / sigma).powi(k)).sum::<f64>() / 40_000.0;
            assert!(moment(1).abs() < 0.03 && (moment(2) - 1.0).abs() < 0.03 && (moment(4) - 3.0).abs() < 0.25);
            let mut seen = [0; 8];
            values.iter().for_each(|x| seen[x.rem_euclid(8) as usize] += 1);
            assert!(seen.iter().all(|&count| (count - 5000_i32).abs() < 400), "{seen:?}");
        }
    }

    #[test]
    fn derived_seeds_differ() {
        let seed = Seed::from_bytes([1; 32]);
        assert_ne!(seed.derived(0).as_bytes(), seed.derived(1).as_bytes());
        assert_eq!(seed.derived(3).as_bytes(), Seed::from_bytes([1; 32]).derived(3).as_bytes());
    }
}
