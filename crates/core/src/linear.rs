//! Linear models: `scores = W x + b` on encrypted samples, with `W` and `b` in the clear on the server.
//!
//! Values go straight into polynomial coefficients, without the usual slot encoding. A weighted sum only needs
//! additions and products by constants, which act on coefficients in the same way, so a polynomial holds `n` real
//! values instead of `n / 2` and the encryption error is not amplified by an encoding.
//!
//! A sample `x` is encrypted as `b[f] = u[f] + e[f] - (a s)[f]`, where `u` is `x` scaled to integers and the polynomials
//! `a` come from one public seed for the whole request. The server
//!
//! 1. multiplies the matrix `b` by the integer weights, an ordinary matrix product modulo word-sized primes;
//! 2. applies the same weights to the polynomials `a`, which it expands from the seed.
//!
//! No evaluation key is involved. There are two layouts:
//!
//! * [`Layout::Samples`]: consecutive coefficients hold the features of one sample. One polynomial `a` serves the whole
//!   request, which makes it the choice for few samples.
//! * [`Layout::Features`]: each polynomial holds one feature of up to `n` samples. The response is smaller for many
//!   samples, because all of them share one polynomial for each output.
//!
//! Only the coefficients of `b` that hold results are returned. The others would reveal partial sums of the weights.

use std::fmt;

use zeroize::Zeroizing;

use crate::modulus::{Factor, Modulus};
use crate::ring::{Ring, SecretKey};
use crate::sample::{SIGMA, Seed};
use crate::security::Security;

/// Ring sizes and number of primes, from the cheapest.
const RINGS: [(usize, usize); 4] = [(1 << 11, 1), (1 << 12, 1), (1 << 12, 2), (1 << 13, 2)];
/// Errors are bounded at this many standard deviations: a value goes beyond with probability below 2^-49.
const DEVIATIONS: f64 = 8.0;
/// Largest scaled input or weight, below every prime.
const MAX_SCALED: f64 = (1_u64 << 48) as f64;
/// Sums of lazily reduced products that fit in a word.
const LAZY_TERMS: usize = 4096;

/// Why a plan, a request or a response was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The model or the samples are not valid.
    Invalid(&'static str),
    /// No parameters reach the precision at the security level.
    Precision,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => f.write_str(reason),
            Self::Precision => f.write_str("no parameters reach the requested precision at this security level"),
        }
    }
}

impl std::error::Error for Error {}

/// How samples are placed in polynomials.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Consecutive coefficients hold the features of a sample.
    Samples,
    /// Each polynomial holds one feature of many samples.
    Features,
}

/// A linear model with everything decided for its encrypted evaluation.
#[derive(Clone, Debug)]
pub struct Plan {
    ring: Ring,
    lower: Vec<f64>,
    upper: Vec<f64>,
    input_scale: f64,
    weight_scale: f64,
    /// Scaled weights, one row for each output.
    weights: Vec<Vec<i64>>,
    intercepts: Vec<i128>,
    error: f64,
}

/// Encrypts samples and decrypts scores. Holds the secret key and nothing about the model except its input ranges and
/// scales.
pub struct Client {
    ring: Ring,
    key: SecretKey,
    lower: Vec<f64>,
    upper: Vec<f64>,
    outputs: usize,
    input_scale: f64,
    weight_scale: f64,
}

/// Evaluates the model on encrypted samples. Holds no key.
pub struct Server {
    ring: Ring,
    features: usize,
    /// For each prime, the weights by output and then feature.
    weights: Vec<Vec<Factor>>,
    /// For each prime, the intercepts by output.
    intercepts: Vec<Vec<u64>>,
}

/// Encrypted samples.
#[derive(Clone)]
pub struct Request {
    seed: Seed,
    samples: usize,
    /// For each prime, the values by sample and then feature.
    values: Vec<Vec<u64>>,
}

/// Encrypted scores.
#[derive(Clone)]
pub struct Response {
    samples: usize,
    /// For each prime, transformed polynomials by output and then group of samples.
    masks: Vec<Vec<u64>>,
    /// For each prime, the scores by sample and then output.
    values: Vec<Vec<u64>>,
}

impl Plan {
    /// Plans a model with one row of `weights` for each output, on inputs clipped to `[lower, upper]`.
    ///
    /// The scores differ from the exact ones by at most `precision`, for every input in the ranges.
    pub fn new(
        weights: &[Vec<f64>],
        intercepts: &[f64],
        lower: &[f64],
        upper: &[f64],
        precision: f64,
        security: Security,
    ) -> Result<Self, Error> {
        let features = lower.len();
        if features == 0 || weights.is_empty() {
            return Err(Error::Invalid("the model needs at least one feature and one output"));
        }
        if upper.len() != features || intercepts.len() != weights.len() || weights.iter().any(|w| w.len() != features) {
            return Err(Error::Invalid("the weights, intercepts and input ranges do not match"));
        }
        let numbers = weights.iter().flatten().chain(intercepts).chain(lower).chain(upper);
        if !numbers.copied().all(f64::is_finite) || lower.iter().zip(upper).any(|(l, u)| l > u) {
            return Err(Error::Invalid("the weights and input ranges must be finite, with lower <= upper"));
        }
        if precision.is_nan() || precision <= 0.0 {
            return Err(Error::Invalid("the precision must be positive"));
        }
        // inputs become u in [-1, 1] with x = middle + half * u
        let range = |f: usize| (f64::midpoint(lower[f], upper[f]), upper[f] / 2.0 - lower[f] / 2.0);
        let scaled: Vec<Vec<f64>> =
            weights.iter().map(|w| w.iter().enumerate().map(|(f, w)| w * range(f).1).collect()).collect();
        let shifted: Vec<f64> = weights
            .iter()
            .zip(intercepts)
            .map(|(w, b)| b + w.iter().enumerate().map(|(f, w)| w * range(f).0).sum::<f64>())
            .collect();
        let largest = |f: &dyn Fn(&Vec<f64>) -> f64| scaled.iter().map(f).fold(0.0, f64::max);
        let sum = largest(&|w| w.iter().map(|x| x.abs()).sum());
        let norm = largest(&|w| w.iter().map(|x| x * x).sum::<f64>().sqrt());
        let top = largest(&|w| w.iter().fold(0.0, |m, x| m.max(x.abs())));
        let bound = scaled
            .iter()
            .zip(&shifted)
            .map(|(w, b)| w.iter().map(|x| x.abs()).sum::<f64>() + b.abs())
            .fold(0.0, f64::max);
        if !bound.is_finite() {
            return Err(Error::Invalid("the scores of the model are too large"));
        }
        // the score error is input_error / input_scale + weight_error / weight_scale
        let input_error = 0.5 * sum + DEVIATIONS * SIGMA * norm;
        let weight_error = 0.5 * features as f64 * 1.01 + 0.5;
        for (n, count) in RINGS {
            let Some(ring) = Ring::new(n, count, security) else { continue };
            // the product of the scales is as large as the scores and their error leave room for
            let room = ring.modulus() as f64 / 2.0 / ((bound + precision) * 1.001);
            let input_scale = if input_error > 0.0 { (input_error * room / weight_error).sqrt() } else { MAX_SCALED };
            let input_scale = input_scale.min(MAX_SCALED).min(room);
            let weight_scale = (room / input_scale).min(if top > 0.0 { MAX_SCALED / top } else { f64::INFINITY });
            let error = input_error / input_scale + weight_error / weight_scale;
            if input_scale < 1.0 || weight_scale < 1.0 || error > precision {
                continue;
            }
            return Ok(Self {
                ring,
                lower: lower.to_vec(),
                upper: upper.to_vec(),
                input_scale,
                weight_scale,
                weights: scaled.iter().map(|w| w.iter().map(|x| (x * weight_scale).round() as i64).collect()).collect(),
                intercepts: shifted.iter().map(|b| (b * input_scale * weight_scale).round() as i128).collect(),
                error,
            });
        }
        Err(Error::Precision)
    }

    /// Coefficients of the ring.
    pub fn ring_size(&self) -> usize {
        self.ring.size()
    }

    /// Bits of the modulus.
    pub fn modulus_bits(&self) -> u32 {
        128 - self.ring.modulus().leading_zeros()
    }

    /// Bound on the difference between the decrypted scores and the exact ones.
    pub fn error(&self) -> f64 {
        self.error
    }

    /// A client with a new secret key.
    pub fn client(&self) -> Client {
        Client {
            ring: self.ring.clone(),
            key: SecretKey::random(&self.ring),
            lower: self.lower.clone(),
            upper: self.upper.clone(),
            outputs: self.weights.len(),
            input_scale: self.input_scale,
            weight_scale: self.weight_scale,
        }
    }

    /// The server of this model.
    pub fn server(&self) -> Server {
        let moduli = || self.ring.tables().iter().map(|t| t.modulus());
        Server {
            ring: self.ring.clone(),
            features: self.lower.len(),
            weights: moduli()
                .map(|m| self.weights.iter().flatten().map(|&w| m.factor(m.from_signed(w))).collect())
                .collect(),
            intercepts: moduli()
                .map(|m| self.intercepts.iter().map(|b| b.rem_euclid(i128::from(m.value())) as u64).collect())
                .collect(),
        }
    }
}

/// The layout for a request, and how many samples share one polynomial for each output.
fn layout(n: usize, features: usize, samples: usize) -> (Layout, usize) {
    if samples.saturating_mul(features) <= n { (Layout::Samples, samples) } else { (Layout::Features, n) }
}

/// Number of the random stream of the polynomial of one feature (0 in [`Layout::Samples`]) in one group of samples.
fn stream(group: usize, features: usize, feature: usize, primes: usize, prime: usize) -> u64 {
    ((group * features + feature) * primes + prime) as u64
}

impl Client {
    /// Encrypts samples, clipping each feature to its range.
    pub fn encrypt(&self, samples: &[Vec<f64>]) -> Result<Request, Error> {
        let (n, features) = (self.ring.size(), self.lower.len());
        if samples.is_empty() || samples.iter().any(|x| x.len() != features) {
            return Err(Error::Invalid("every sample needs one value for each feature of the model"));
        }
        if !samples.iter().flatten().copied().all(f64::is_finite) {
            return Err(Error::Invalid("the samples must be finite"));
        }
        let (seed, secret) = (Seed::random(), Seed::random());
        let mut errors = secret.sampler(0);
        let scaled: Zeroizing<Vec<i64>> = Zeroizing::new(
            samples
                .iter()
                .flat_map(|x| x.iter().enumerate())
                .map(|(f, &x)| {
                    let half = self.upper[f] / 2.0 - self.lower[f] / 2.0;
                    let middle = f64::midpoint(self.lower[f], self.upper[f]);
                    let u = if half > 0.0 { ((x - middle) / half).clamp(-1.0, 1.0) } else { 0.0 };
                    (u * self.input_scale).round() as i64 + errors.gaussian()
                })
                .collect(),
        );
        let (kind, group_size) = layout(n, features, samples.len());
        let primes = self.ring.tables().len();
        let mut values = Vec::with_capacity(primes);
        for (p, table) in self.ring.tables().iter().enumerate() {
            let m = table.modulus();
            let mut b: Vec<u64> = scaled.iter().map(|&x| m.from_signed(x)).collect();
            let mut a = Zeroizing::new(vec![0; n]);
            for (g, rows) in b.chunks_mut(group_size * features).enumerate() {
                for f in 0..if kind == Layout::Samples { 1 } else { features } {
                    seed.sampler(stream(g, features, f, primes, p)).uniform(m, &mut a);
                    self.key.multiply(&self.ring, p, &mut a);
                    match kind {
                        Layout::Samples => rows.iter_mut().zip(a.iter()).for_each(|(x, &y)| *x = m.sub(*x, y)),
                        Layout::Features => {
                            let column = rows.iter_mut().skip(f).step_by(features);
                            column.zip(a.iter()).for_each(|(x, &y)| *x = m.sub(*x, y));
                        }
                    }
                }
            }
            values.push(b);
        }
        Ok(Request { seed, samples: samples.len(), values })
    }

    /// Decrypts the scores, one row for each sample.
    pub fn decrypt(&self, response: &Response) -> Result<Vec<Vec<f64>>, Error> {
        let (n, features) = (self.ring.size(), self.lower.len());
        let (kind, group_size) = layout(n, features, response.samples);
        let groups = response.samples.div_ceil(group_size.max(1));
        let size = |count: usize| count.checked_mul(self.outputs).ok_or(Error::Invalid("the response is too large"));
        let expected = [size(groups.saturating_mul(n))?, size(response.samples)?];
        check(&self.ring, &[(&response.masks, expected[0]), (&response.values, expected[1])], response.samples)?;
        let mut plain: Vec<Zeroizing<Vec<u64>>> = Vec::with_capacity(self.ring.tables().len());
        for (p, table) in self.ring.tables().iter().enumerate() {
            let m = table.modulus();
            let mut out = Zeroizing::new(response.values[p].clone());
            for (i, mask) in response.masks[p].chunks_exact(n).enumerate() {
                let (output, group) = (i / groups, i % groups);
                let mut a = Zeroizing::new(mask.to_vec());
                self.key.multiply(&self.ring, p, &mut a);
                let first = group * group_size;
                for s in first..response.samples.min(first + group_size) {
                    let position = if kind == Layout::Samples { s * features } else { s - first };
                    let x = &mut out[s * self.outputs + output];
                    *x = m.add(*x, a[position]);
                }
            }
            plain.push(out);
        }
        let scale = self.input_scale * self.weight_scale;
        let score = |i: usize| {
            let residues: Vec<u64> = plain.iter().map(|r| r[i]).collect();
            self.ring.center(&residues) as f64 / scale
        };
        Ok((0..response.samples).map(|s| (s * self.outputs..(s + 1) * self.outputs).map(score).collect()).collect())
    }
}

/// Refuses data of the wrong shape or with values outside the modulus.
fn check(ring: &Ring, parts: &[(&Vec<Vec<u64>>, usize)], samples: usize) -> Result<(), Error> {
    let canonical = |x: &Vec<u64>, m: Modulus| x.iter().all(|&v| v < m.value());
    let valid = samples > 0
        && parts.iter().all(|(residues, len)| {
            residues.len() == ring.tables().len()
                && residues.iter().zip(ring.tables()).all(|(x, t)| x.len() == *len && canonical(x, t.modulus()))
        });
    if valid { Ok(()) } else { Err(Error::Invalid("the encrypted data does not match the model")) }
}

impl Server {
    /// Computes the encrypted scores of the encrypted samples.
    pub fn run(&self, request: &Request) -> Result<Response, Error> {
        let (n, features, samples) = (self.ring.size(), self.features, request.samples);
        let expected = samples.checked_mul(features).ok_or(Error::Invalid("the request is too large"))?;
        check(&self.ring, &[(&request.values, expected)], samples)?;
        let (kind, group_size) = layout(n, features, samples);
        let groups = samples.div_ceil(group_size);
        let primes = self.ring.tables().len();
        let mut response = Response { samples, masks: Vec::new(), values: Vec::new() };
        for (p, table) in self.ring.tables().iter().enumerate() {
            let m = table.modulus();
            let rows = || self.weights[p].chunks_exact(features);
            let scores = request.values[p]
                .chunks_exact(features)
                .flat_map(|x| rows().zip(&self.intercepts[p]).map(move |(w, &b)| m.add(weighted_sum(m, x, w), b)));
            response.values.push(scores.collect());
            response.masks.push(match kind {
                Layout::Samples => {
                    let mut a = vec![0; n];
                    request.seed.sampler(stream(0, features, 0, primes, p)).uniform(m, &mut a);
                    rows()
                        .flat_map(|w| {
                            // the polynomial sum_f w_f X^-f moves the score of sample s to coefficient s * features
                            let mut c = vec![0; n];
                            c[0] = w[0].w;
                            (1..features).for_each(|f| c[n - f] = m.neg(w[f].w));
                            table.forward(&mut c);
                            c.iter_mut().zip(&a).for_each(|(x, &y)| *x = m.mul(*x, y));
                            c
                        })
                        .collect()
                }
                Layout::Features => {
                    let mut out = vec![0; self.intercepts[p].len() * groups * n];
                    let mut a = vec![0; n];
                    for g in 0..groups {
                        for f in 0..features {
                            request.seed.sampler(stream(g, features, f, primes, p)).uniform(m, &mut a);
                            for (k, w) in rows().enumerate() {
                                let sums = &mut out[(k * groups + g) * n..][..n];
                                sums.iter_mut().zip(&a).for_each(|(x, &y)| *x += m.mul_lazy(y, w[f]));
                                if f % LAZY_TERMS == LAZY_TERMS - 1 || f == features - 1 {
                                    let one = m.factor(1);
                                    sums.iter_mut().for_each(|x| *x = m.mul_factor(*x, one));
                                }
                            }
                        }
                    }
                    out
                }
            });
        }
        Ok(response)
    }
}

/// `sum_f w_f x_f` modulo a prime.
fn weighted_sum(m: Modulus, x: &[u64], w: &[Factor]) -> u64 {
    let one = m.factor(1);
    x.chunks(LAZY_TERMS).zip(w.chunks(LAZY_TERMS)).fold(0, |acc, (x, w)| {
        let sum: u64 = x.iter().zip(w).map(|(&x, &w)| m.mul_lazy(x, w)).sum();
        m.mul_factor(acc + sum, one)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Repeatable values in `[-1, 1)`.
    fn numbers(count: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (state >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
            })
            .collect()
    }

    struct Model {
        weights: Vec<Vec<f64>>,
        intercepts: Vec<f64>,
        lower: Vec<f64>,
        upper: Vec<f64>,
    }

    impl Model {
        fn new(features: usize, outputs: usize) -> Self {
            Self {
                weights: (0..outputs).map(|k| numbers(features, 10 + k as u64)).collect(),
                intercepts: numbers(outputs, 1).iter().map(|b| 3.0 * b).collect(),
                lower: numbers(features, 2).iter().map(|x| x - 3.0).collect(),
                upper: numbers(features, 3).iter().map(|x| x + 5.0).collect(),
            }
        }

        fn plan(&self, precision: f64) -> Result<Plan, Error> {
            Plan::new(&self.weights, &self.intercepts, &self.lower, &self.upper, precision, Security::Bits128)
        }

        fn samples(&self, count: usize) -> Vec<Vec<f64>> {
            let at = |u: f64, f: usize| self.lower[f] + (u + 1.0) / 2.0 * (self.upper[f] - self.lower[f]);
            numbers(count * self.lower.len(), 4)
                .chunks(self.lower.len())
                .map(|u| u.iter().enumerate().map(|(f, &u)| at(u, f)).collect())
                .collect()
        }

        /// Largest difference between encrypted and exact scores.
        fn difference(&self, plan: &Plan, samples: &[Vec<f64>]) -> f64 {
            let client = plan.client();
            let response = plan.server().run(&client.encrypt(samples).unwrap()).unwrap();
            let scores = client.decrypt(&response).unwrap();
            assert_eq!(scores.len(), samples.len());
            let exact = |x: &[f64], k: usize| {
                self.weights[k].iter().zip(x).map(|(w, x)| w * x).sum::<f64>() + self.intercepts[k]
            };
            let pairs = samples.iter().zip(&scores);
            pairs.flat_map(|(x, s)| s.iter().enumerate().map(|(k, s)| (s - exact(x, k)).abs())).fold(0.0, f64::max)
        }
    }

    #[test]
    fn encrypted_scores_match_the_model() {
        for (features, outputs, samples) in
            [(1, 1, 1), (30, 1, 1), (30, 1, 40), (30, 3, 500), (7, 2, 2048), (5, 2, 4100), (3000, 1, 2), (5000, 1, 3)]
        {
            let model = Model::new(features, outputs);
            for precision in [0.05, 1e-6] {
                let plan = model.plan(precision).unwrap();
                let difference = model.difference(&plan, &model.samples(samples));
                assert!(plan.error() <= precision);
                assert!(difference <= plan.error(), "{features} {outputs} {samples}: {difference} > {}", plan.error());
            }
        }
    }

    #[test]
    fn precision_chooses_the_ring() {
        let model = Model::new(30, 1);
        assert_eq!(model.plan(1e-2).unwrap().ring_size(), 1 << 11);
        let fine = model.plan(1e-9).unwrap();
        assert_eq!((fine.ring_size(), fine.modulus_bits()), (1 << 12, 100));
        assert_eq!(model.plan(1e-30).unwrap_err(), Error::Precision);
    }

    #[test]
    fn inputs_at_and_beyond_the_ranges_are_clipped() {
        let model = Model::new(12, 2);
        let plan = model.plan(1e-6).unwrap();
        let corners = vec![model.lower.clone(), model.upper.clone()];
        assert!(model.difference(&plan, &corners) <= plan.error());
        let client = plan.client();
        let beyond: Vec<f64> = model.upper.iter().map(|x| x + 1e6).collect();
        let run =
            |x: &[f64]| client.decrypt(&plan.server().run(&client.encrypt(&[x.to_vec()]).unwrap()).unwrap()).unwrap();
        let (a, b) = (run(&beyond), run(&model.upper));
        assert!(a[0].iter().zip(&b[0]).all(|(a, b)| (a - b).abs() <= 2.0 * plan.error()));
    }

    #[test]
    fn constant_features_and_zero_weights_work() {
        let model = Model {
            weights: vec![vec![2.0, 0.0]],
            intercepts: vec![0.5],
            lower: vec![4.0, -1.0],
            upper: vec![4.0, 1.0],
        };
        let plan = model.plan(1e-6).unwrap();
        assert!(model.difference(&plan, &[vec![4.0, 0.3]]) <= 1e-6);
        let zero = Model { weights: vec![vec![0.0]], intercepts: vec![0.0], lower: vec![0.0], upper: vec![1.0] };
        assert!(zero.difference(&zero.plan(1e-6).unwrap(), &[vec![0.4]]) <= 1e-6);
    }

    #[test]
    fn encryption_is_randomized_and_needs_the_right_key() {
        let model = Model::new(4, 1);
        let plan = model.plan(1e-6).unwrap();
        let (client, other) = (plan.client(), plan.client());
        let x = model.samples(1);
        let (first, second) = (client.encrypt(&x).unwrap(), client.encrypt(&x).unwrap());
        assert_ne!(first.values, second.values);
        assert_ne!(first.seed.as_bytes(), second.seed.as_bytes());
        let response = plan.server().run(&first).unwrap();
        let (right, wrong) = (client.decrypt(&response).unwrap(), other.decrypt(&response).unwrap());
        assert!((right[0][0] - wrong[0][0]).abs() > 1e-3);
    }

    #[test]
    fn malformed_data_is_refused() {
        let model = Model::new(4, 1);
        let plan = model.plan(1e-6).unwrap();
        let (client, server) = (plan.client(), plan.server());
        assert!(client.encrypt(&[]).is_err());
        assert!(client.encrypt(&[vec![0.0; 3]]).is_err());
        assert!(client.encrypt(&[vec![f64::NAN; 4]]).is_err());
        let good = client.encrypt(&model.samples(2)).unwrap();
        let change = |f: &dyn Fn(&mut Request)| {
            let mut bad = good.clone();
            f(&mut bad);
            server.run(&bad).is_err()
        };
        assert!(change(&|r| r.samples = 0));
        assert!(change(&|r| r.samples = 3));
        assert!(change(&|r| r.samples = usize::MAX));
        assert!(change(&|r| r.values[0][0] = u64::MAX));
        assert!(change(&|r| r.values.truncate(1)));
        let mut response = server.run(&good).unwrap();
        response.masks[1][7] = 1 << 50;
        assert!(client.decrypt(&response).is_err());
        response.samples = usize::MAX;
        assert!(client.decrypt(&response).is_err());
    }

    #[test]
    fn invalid_models_are_refused() {
        let plan = |w: Vec<f64>, lower: f64, precision| {
            Plan::new(&[w], &[0.0], &[lower], &[1.0], precision, Security::Bits128)
        };
        assert!(plan(vec![1.0], 0.0, 1e-3).is_ok());
        assert!(plan(vec![1.0, 2.0], 0.0, 1e-3).is_err());
        assert!(plan(vec![f64::INFINITY], 0.0, 1e-3).is_err());
        assert!(plan(vec![1.0], 2.0, 1e-3).is_err());
        assert!(plan(vec![1.0], 0.0, 0.0).is_err());
        assert!(plan(vec![1.0], 0.0, f64::NAN).is_err());
    }
}
