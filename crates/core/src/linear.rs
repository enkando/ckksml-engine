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
//! * [`Layout::Samples`]: consecutive coefficients hold the features of one sample. A polynomial `a` serves as many
//!   samples as fit in it, which makes it the choice for few samples.
//! * [`Layout::Features`]: each polynomial holds one feature of up to `n` samples. The response is smaller for many
//!   samples, because all of them share one polynomial for each output.
//!
//! Only the coefficients of `b` that hold results are returned, because the others are not needed. This does not hide the
//! model: the client knows the polynomials `a`, so it can compute the weights from the response of the server.

use std::fmt;
use std::sync::OnceLock;

use zeroize::Zeroizing;

use crate::ckks::integers::round;
use crate::modulus::{MAX_BITS, Modulus, Wide};
use crate::ntt::Ntt;
use crate::ring::{Ring, SecretKey, to_double};
use crate::sample::{SIGMA, Seed};
use crate::security::Security;
use crate::wire::{Kind, Malformed, Reader, Writer};

/// Ring sizes and number of primes, from the cheapest.
const RINGS: [(usize, usize); 4] = [(1 << 11, 1), (1 << 12, 1), (1 << 12, 2), (1 << 13, 2)];
/// Errors are bounded at this many standard deviations: a value goes beyond with probability below 2^-49.
const DEVIATIONS: f64 = 8.0;
/// Largest scaled input or weight, below every prime.
const MAX_SCALED: f64 = (1_u64 << 48) as f64;
/// Most features of a model: sums of that many products of residues fit in 128 bits.
const MAX_FEATURES: usize = 1 << (128 - 2 * MAX_BITS);
/// More outputs than any model has. Sizes computed from it do not overflow.
const MAX_OUTPUTS: usize = 1 << 20;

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

impl From<Malformed> for Error {
    fn from(_: Malformed) -> Self {
        Self::Invalid("the bytes are damaged or belong to another kind of object or version")
    }
}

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
    spec: Spec,
    /// Scaled weights, one row for each output.
    weights: Vec<Vec<i64>>,
    intercepts: Vec<i128>,
    error: f64,
}

/// What clients need to know about a model: the parameters, the input ranges and the scales. It is public.
#[derive(Clone, Debug)]
pub struct Spec {
    id: Id,
    ring: Ring,
    security: Security,
    lower: Vec<f64>,
    upper: Vec<f64>,
    outputs: usize,
    input_scale: f64,
    weight_scale: f64,
}

/// Identifies a plan in requests and responses, so that data of another model is refused. It is random: a digest of the
/// weights would let clients test guesses of the model.
type Id = [u8; 16];

/// Encrypts samples and decrypts scores. Holds the secret key and the public description of the model.
pub struct Client {
    spec: Spec,
    key: SecretKey,
}

/// Evaluates the model on encrypted samples. Holds no key.
pub struct Server {
    spec: Spec,
    /// Scaled weights by output and then feature, as stored.
    scaled_weights: Vec<i64>,
    /// Scaled intercepts by output, as stored.
    scaled_intercepts: Vec<i128>,
    /// For each prime, the weights by output and then feature.
    weights: Vec<Vec<u64>>,
    /// For each prime, the intercepts by output.
    intercepts: Vec<Vec<u64>>,
    /// For each prime and output, the transform of the polynomial of the weights in [`Layout::Samples`], once needed.
    polynomials: OnceLock<Vec<Vec<u64>>>,
}

/// Encrypted samples.
#[derive(Clone)]
pub struct Request {
    id: Id,
    seed: Seed,
    samples: usize,
    /// For each prime, the values by sample and then feature.
    values: Vec<Vec<u64>>,
}

/// Encrypted scores.
#[derive(Clone)]
pub struct Response {
    id: Id,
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
        if features > MAX_FEATURES {
            return Err(Error::Invalid("the model has too many features"));
        }
        if weights.len() > MAX_OUTPUTS {
            return Err(Error::Invalid("the model has too many outputs"));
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
        // the rounding of a weight counts once for the input and once for its encryption error
        let weight_error = |input_scale: f64| 0.5 * features as f64 * (1.0 + DEVIATIONS * SIGMA / input_scale) + 0.5;
        let usual = weight_error(MAX_SCALED);
        for (n, count) in RINGS {
            let Some(ring) = Ring::new(n, count, security) else { continue };
            // the product of the scales is as large as the scores and their error leave room for
            let room = ring.modulus() as f64 / 2.0 / ((bound + precision) * 1.001);
            let input_scale = if input_error > 0.0 { (input_error * room / usual).sqrt() } else { MAX_SCALED };
            let input_scale = input_scale.min(MAX_SCALED).min(room);
            let weight_scale = (room / input_scale).min(if top > 0.0 { MAX_SCALED / top } else { f64::INFINITY });
            let error = input_error / input_scale + weight_error(input_scale) / weight_scale;
            if input_scale < 1.0 || weight_scale < 1.0 || error > precision {
                continue;
            }
            return Ok(Self {
                spec: Spec {
                    id: new_id(),
                    ring,
                    security,
                    lower: lower.to_vec(),
                    upper: upper.to_vec(),
                    outputs: weights.len(),
                    input_scale,
                    weight_scale,
                },
                weights: scaled.iter().map(|w| w.iter().map(|x| (x * weight_scale).round() as i64).collect()).collect(),
                intercepts: shifted.iter().map(|b| (b * input_scale * weight_scale).round() as i128).collect(),
                error,
            });
        }
        Err(Error::Precision)
    }

    /// Coefficients of the ring.
    pub fn ring_size(&self) -> usize {
        self.spec.ring.size()
    }

    /// Bits of the modulus.
    pub fn modulus_bits(&self) -> u32 {
        128 - self.spec.ring.modulus().leading_zeros()
    }

    /// Bound on the difference between the decrypted scores and the exact ones.
    pub fn error(&self) -> f64 {
        self.error
    }

    /// The public description for clients.
    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    /// A client with a new secret key.
    pub fn client(&self) -> Client {
        self.spec.client()
    }

    /// The server of this model.
    pub fn server(&self) -> Server {
        Server::new(self.spec.clone(), self.weights.iter().flatten().copied().collect(), self.intercepts.clone())
    }
}

impl Spec {
    /// A client with a new secret key.
    pub fn client(&self) -> Client {
        self.client_with(Seed::random())
    }

    fn client_with(&self, seed: Seed) -> Client {
        Client { spec: self.clone(), key: SecretKey::from_seed(&self.ring, seed) }
    }

    fn write(&self, out: &mut Writer) {
        out.bytes(&self.id).bytes(&[self.security as u8, self.ring.tables().len() as u8]).number(self.ring.size());
        out.number(self.lower.len()).number(self.outputs).floats(&[self.input_scale, self.weight_scale]);
        out.floats(&self.lower).floats(&self.upper);
    }

    fn read(data: &mut Reader) -> Result<Self, Error> {
        let id = data.array()?;
        let [security, primes] = data.array()?;
        let security =
            [Security::Bits128, Security::Bits192, Security::Bits256].into_iter().find(|&s| s as u8 == security);
        let (n, features, outputs) = (data.number()?, data.number()?, data.number()?);
        let scales = data.floats(2)?;
        let (lower, upper) = (data.floats(features)?, data.floats(features)?);
        let ring = security.filter(|_| (1..=2).contains(&primes)).and_then(|s| Ring::new(n, primes.into(), s));
        let (Some(security), Some(ring)) = (security, ring) else {
            return Err(Error::Invalid("the parameters are not secure or not supported"));
        };
        let ranges = lower.iter().zip(&upper).all(|(l, u)| l.is_finite() && u.is_finite() && l <= u);
        let scaled = scales[0] <= MAX_SCALED && scales.iter().all(|s| s.is_finite() && *s >= 1.0);
        let sizes = (1..=MAX_FEATURES).contains(&features) && (1..=MAX_OUTPUTS).contains(&outputs);
        if !sizes || !ranges || !scaled {
            return Err(Malformed.into());
        }
        Ok(Self { id, ring, security, lower, upper, outputs, input_scale: scales[0], weight_scale: scales[1] })
    }

    /// The bytes to send to clients.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Writer::new(Kind::LinearSpec);
        self.write(&mut out);
        out.finish()
    }

    /// Reads [`Spec::to_bytes`]. Insecure parameters are refused.
    pub fn from_bytes(data: &[u8]) -> Result<Self, Error> {
        let mut data = Reader::new(data, Kind::LinearSpec)?;
        let spec = Self::read(&mut data)?;
        data.finish()?;
        Ok(spec)
    }
}

impl Request {
    /// Number of samples.
    pub fn samples(&self) -> usize {
        self.samples
    }

    /// The bytes to send to the server.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Writer::new(Kind::LinearRequest);
        out.bytes(&self.id).bytes(self.seed.as_bytes()).number(self.samples);
        write_residues(&mut out, &self.values);
        out.finish()
    }

    /// Reads [`Request::to_bytes`].
    pub fn from_bytes(data: &[u8]) -> Result<Self, Error> {
        let mut data = Reader::new(data, Kind::LinearRequest)?;
        let (id, seed, samples) = (data.array()?, Seed::from_bytes(data.array()?), data.number()?);
        let values = read_residues(&mut data)?;
        data.finish()?;
        Ok(Self { id, seed, samples, values })
    }
}

impl Response {
    /// Number of samples.
    pub fn samples(&self) -> usize {
        self.samples
    }

    /// The bytes to send to the client.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Writer::new(Kind::LinearResponse);
        out.bytes(&self.id).number(self.samples);
        write_residues(&mut out, &self.masks);
        write_residues(&mut out, &self.values);
        out.finish()
    }

    /// Reads [`Response::to_bytes`].
    pub fn from_bytes(data: &[u8]) -> Result<Self, Error> {
        let mut data = Reader::new(data, Kind::LinearResponse)?;
        let (id, samples) = (data.array()?, data.number()?);
        let (masks, values) = (read_residues(&mut data)?, read_residues(&mut data)?);
        data.finish()?;
        Ok(Self { id, samples, masks, values })
    }
}

/// Appends lists of residues, one for each prime and all of the same length.
fn write_residues(out: &mut Writer, x: &[Vec<u64>]) {
    out.bytes(&[x.len() as u8]).number(x[0].len());
    x.iter().for_each(|x| {
        out.residues(x);
    });
}

fn read_residues(data: &mut Reader) -> Result<Vec<Vec<u64>>, Malformed> {
    let [primes] = data.array()?;
    let count = data.number()?;
    if !(1..=2).contains(&primes) {
        return Err(Malformed);
    }
    (0..primes).map(|_| data.residues(count)).collect()
}

fn new_id() -> Id {
    let mut id = Id::default();
    id.copy_from_slice(&Seed::random().as_bytes()[..size_of::<Id>()]);
    id
}

/// The layout for a request, and how many samples share one polynomial for each output. The client and the server find
/// the same one, since it only depends on public sizes.
fn layout(n: usize, features: usize, outputs: usize, samples: usize) -> (Layout, usize) {
    let each = n / features;
    if each == 0 {
        return (Layout::Features, n);
    }
    // polynomials to expand and to transform: one for each group and each of its outputs, or one for each feature
    let groups = samples.div_ceil(each);
    let fewer = groups.saturating_mul(2 + 2 * outputs) <= features;
    if groups <= 1 || fewer { (Layout::Samples, each) } else { (Layout::Features, n) }
}

/// Number of the random stream of the polynomial of one feature (0 in [`Layout::Samples`]) in one group of samples.
fn stream(group: usize, features: usize, feature: usize, primes: usize, prime: usize) -> u64 {
    ((group * features + feature) * primes + prime) as u64
}

impl Client {
    /// The bytes to store. They hold the secret key: anyone who reads them can decrypt.
    pub fn to_bytes(&self) -> Zeroizing<Vec<u8>> {
        // it must not grow: the memory it would leave behind has the key
        let mut out = Writer::with_capacity(Kind::LinearClient, 32 + self.spec.to_bytes().len());
        out.bytes(self.key.seed().as_bytes());
        self.spec.write(&mut out);
        Zeroizing::new(out.finish())
    }

    /// Reads [`Client::to_bytes`].
    pub fn from_bytes(data: &[u8]) -> Result<Self, Error> {
        let mut data = Reader::new(data, Kind::LinearClient)?;
        let seed = Seed::from_bytes(data.array()?);
        let spec = Spec::read(&mut data)?;
        data.finish()?;
        Ok(spec.client_with(seed))
    }

    /// Encrypts samples, clipping each feature to its range.
    pub fn encrypt(&self, samples: &[Vec<f64>]) -> Result<Request, Error> {
        let (n, features) = (self.spec.ring.size(), self.spec.lower.len());
        if samples.is_empty() || samples.iter().any(|x| x.len() != features) {
            return Err(Error::Invalid("every sample needs one value for each feature of the model"));
        }
        if !samples.iter().flatten().copied().all(f64::is_finite) {
            return Err(Error::Invalid("the samples must be finite"));
        }
        let (seed, secret) = (Seed::random(), Seed::random());
        let mut errors = secret.sampler(0);
        let mut scaled = Zeroizing::new(vec![0; samples.len() * features]);
        for (out, x) in scaled.chunks_exact_mut(features).zip(samples) {
            for (f, (out, &x)) in out.iter_mut().zip(x).enumerate() {
                let half = self.spec.upper[f] / 2.0 - self.spec.lower[f] / 2.0;
                let middle = f64::midpoint(self.spec.lower[f], self.spec.upper[f]);
                let u = if half > 0.0 { ((x - middle) / half).clamp(-1.0, 1.0) } else { 0.0 };
                *out = round(u * self.spec.input_scale) as i64 + errors.gaussian();
            }
        }
        let (kind, group_size) = layout(n, features, self.spec.outputs, samples.len());
        let primes = self.spec.ring.tables().len();
        let mut values = Vec::with_capacity(primes);
        for (p, table) in self.spec.ring.tables().iter().enumerate() {
            let m = table.modulus();
            let mut b: Vec<u64> = scaled.iter().map(|&x| m.from_signed(x)).collect();
            let mut a = Zeroizing::new(vec![0; n]);
            for (g, rows) in b.chunks_mut(group_size * features).enumerate() {
                for f in 0..if kind == Layout::Samples { 1 } else { features } {
                    seed.sampler(stream(g, features, f, primes, p)).uniform(m, &mut a);
                    self.key.multiply(&self.spec.ring, p, &mut a);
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
        Ok(Request { id: self.spec.id, seed, samples: samples.len(), values })
    }

    /// Decrypts the scores, by sample and then output.
    pub fn decrypt(&self, response: &Response) -> Result<Vec<f64>, Error> {
        let (n, features) = (self.spec.ring.size(), self.spec.lower.len());
        same_model(self.spec.id, response.id)?;
        let (kind, group_size) = layout(n, features, self.spec.outputs, response.samples);
        let groups = response.samples.div_ceil(group_size.max(1));
        let size =
            |count: usize| count.checked_mul(self.spec.outputs).ok_or(Error::Invalid("the response is too large"));
        let expected = [size(groups.saturating_mul(n))?, size(response.samples)?];
        check(&self.spec.ring, &[(&response.masks, expected[0]), (&response.values, expected[1])], response.samples)?;
        let mut plain: Vec<Zeroizing<Vec<u64>>> = Vec::with_capacity(self.spec.ring.tables().len());
        for (p, table) in self.spec.ring.tables().iter().enumerate() {
            let m = table.modulus();
            let mut out = Zeroizing::new(response.values[p].clone());
            for (i, mask) in response.masks[p].chunks_exact(n).enumerate() {
                let (output, group) = (i / groups, i % groups);
                let mut a = Zeroizing::new(mask.to_vec());
                self.key.multiply(&self.spec.ring, p, &mut a);
                let first = group * group_size;
                for s in first..response.samples.min(first + group_size) {
                    let position = if kind == Layout::Samples { (s - first) * features } else { s - first };
                    let x = &mut out[s * self.spec.outputs + output];
                    *x = m.add(*x, a[position]);
                }
            }
            plain.push(out);
        }
        let scale = self.spec.input_scale * self.spec.weight_scale;
        let (first, second) = (&plain[0], plain.get(1));
        let score = |i: usize| {
            let residues = [first[i], second.map_or(0, |r| r[i])];
            to_double(self.spec.ring.center(&residues[..plain.len()])) / scale
        };
        Ok((0..response.samples * self.spec.outputs).map(score).collect())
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

/// Refuses data of another model.
fn same_model(ours: Id, theirs: Id) -> Result<(), Error> {
    if ours == theirs { Ok(()) } else { Err(Error::Invalid("the encrypted data belongs to another model")) }
}

impl Server {
    fn new(spec: Spec, scaled_weights: Vec<i64>, scaled_intercepts: Vec<i128>) -> Self {
        let moduli = || spec.ring.tables().iter().map(|t| t.modulus());
        let weights = moduli().map(|m| scaled_weights.iter().map(|&w| m.from_signed(w)).collect()).collect();
        let residues = |m: Modulus| scaled_intercepts.iter().map(move |b| b.rem_euclid(i128::from(m.value())) as u64);
        let intercepts = moduli().map(|m| residues(m).collect()).collect();
        Self { weights, intercepts, spec, scaled_weights, scaled_intercepts, polynomials: OnceLock::new() }
    }

    /// The transforms of `sum_f w_f X^-f`, which moves the score of sample `s` to coefficient `s * features`.
    fn polynomials(&self) -> &[Vec<u64>] {
        let (n, features) = (self.spec.ring.size(), self.spec.lower.len());
        self.polynomials.get_or_init(|| {
            let of_prime = |(table, weights): (&Ntt, &Vec<u64>)| {
                let mut out = vec![0; weights.len() / features * n];
                for (c, w) in out.chunks_exact_mut(n).zip(weights.chunks_exact(features)) {
                    c[0] = w[0];
                    (1..features).for_each(|f| c[n - f] = table.modulus().neg(w[f]));
                    table.forward(c);
                }
                out
            };
            self.spec.ring.tables().iter().zip(&self.weights).map(of_prime).collect()
        })
    }

    /// The bytes to store. They hold the model.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Writer::new(Kind::LinearServer);
        self.spec.write(&mut out);
        self.scaled_weights.iter().for_each(|w| {
            out.bytes(&w.to_le_bytes());
        });
        self.scaled_intercepts.iter().for_each(|b| {
            out.bytes(&b.to_le_bytes());
        });
        out.finish()
    }

    /// Reads [`Server::to_bytes`].
    pub fn from_bytes(data: &[u8]) -> Result<Self, Error> {
        let mut data = Reader::new(data, Kind::LinearServer)?;
        let spec = Spec::read(&mut data)?;
        let count = spec.outputs.checked_mul(spec.lower.len()).ok_or(Malformed)?;
        let weights = data.bytes(count.checked_mul(8).ok_or(Malformed)?)?.as_chunks().0;
        let weights: Vec<i64> = weights.iter().map(|&b| i64::from_le_bytes(b)).collect();
        let intercepts = data.bytes(spec.outputs.checked_mul(16).ok_or(Malformed)?)?.as_chunks().0;
        let intercepts = intercepts.iter().map(|&b| i128::from_le_bytes(b)).collect();
        data.finish()?;
        if weights.iter().any(|w| w.unsigned_abs() > MAX_SCALED as u64) {
            return Err(Malformed.into());
        }
        Ok(Self::new(spec, weights, intercepts))
    }

    /// Computes the encrypted scores of the encrypted samples.
    pub fn run(&self, request: &Request) -> Result<Response, Error> {
        let (n, features, samples) = (self.spec.ring.size(), self.spec.lower.len(), request.samples);
        same_model(self.spec.id, request.id)?;
        let expected = samples.checked_mul(features).ok_or(Error::Invalid("the request is too large"))?;
        check(&self.spec.ring, &[(&request.values, expected)], samples)?;
        let (kind, group_size) = layout(n, features, self.spec.outputs, samples);
        let groups = samples.div_ceil(group_size);
        let primes = self.spec.ring.tables().len();
        let mut response = Response { id: self.spec.id, samples, masks: Vec::new(), values: Vec::new() };
        for (p, table) in self.spec.ring.tables().iter().enumerate() {
            let m = table.modulus();
            let wide = m.wide();
            let rows = || self.weights[p].chunks_exact(features);
            let scores = request.values[p]
                .chunks_exact(features)
                .flat_map(|x| rows().zip(&self.intercepts[p]).map(move |(w, &b)| m.add(weighted_sum(wide, x, w), b)));
            response.values.push(scores.collect());
            let mut a = vec![0; n];
            response.masks.push(match kind {
                Layout::Samples => {
                    let outputs = self.intercepts[p].len();
                    let mut out = vec![0; outputs * groups * n];
                    for g in 0..groups {
                        request.seed.sampler(stream(g, features, 0, primes, p)).uniform(m, &mut a);
                        for (k, c) in self.polynomials()[p].chunks_exact(n).enumerate() {
                            let mask = &mut out[(k * groups + g) * n..][..n];
                            let values = c.iter().zip(&a).map(|(&x, &y)| wide.reduce(u128::from(x) * u128::from(y)));
                            mask.iter_mut().zip(values).for_each(|(out, x)| *out = x);
                        }
                    }
                    out
                }
                Layout::Features => {
                    let outputs = self.intercepts[p].len();
                    let mut out = vec![0; outputs * groups * n];
                    let mut sums = vec![0_u128; outputs * n];
                    for g in 0..groups {
                        sums.fill(0);
                        for f in 0..features {
                            request.seed.sampler(stream(g, features, f, primes, p)).uniform(m, &mut a);
                            for (sums, w) in sums.chunks_exact_mut(n).zip(rows()) {
                                let w = u128::from(w[f]);
                                sums.iter_mut().zip(&a).for_each(|(x, &y)| *x += w * u128::from(y));
                            }
                        }
                        for (k, sums) in sums.chunks_exact(n).enumerate() {
                            let mask = &mut out[(k * groups + g) * n..][..n];
                            mask.iter_mut().zip(sums).for_each(|(x, &sum)| *x = wide.reduce(sum));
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
fn weighted_sum(wide: Wide, x: &[u64], w: &[u64]) -> u64 {
    wide.reduce(x.iter().zip(w).map(|(&x, &w)| u128::from(x) * u128::from(w)).sum())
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
            assert_eq!(scores.len(), samples.len() * self.weights.len());
            let exact = |x: &[f64], k: usize| {
                self.weights[k].iter().zip(x).map(|(w, x)| w * x).sum::<f64>() + self.intercepts[k]
            };
            let pairs = samples.iter().zip(scores.chunks_exact(self.weights.len()));
            pairs.flat_map(|(x, s)| s.iter().enumerate().map(|(k, s)| (s - exact(x, k)).abs())).fold(0.0, f64::max)
        }
    }

    #[test]
    fn encrypted_scores_match_the_model() {
        for (features, outputs, samples) in [
            (1, 1, 1),
            (30, 1, 1),
            (30, 1, 40),
            (30, 3, 500),
            (7, 2, 2048),
            (5, 2, 4100),
            (3000, 1, 2),
            (5000, 1, 3),
            (100, 2, 500),
        ] {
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
    fn requests_of_medium_size_send_several_groups_of_samples() {
        let (n, features) = (1 << 12, 30);
        assert_eq!(layout(n, features, 1, 1), (Layout::Samples, 136));
        assert_eq!(layout(n, features, 1, 7 * 136), (Layout::Samples, 136));
        assert_eq!(layout(n, features, 1, 7 * 136 + 1), (Layout::Features, n));
        assert_eq!(layout(n, features, 20, 137), (Layout::Features, n));
        assert_eq!(layout(n, n + 1, 1, 1), (Layout::Features, n));
        let model = Model::new(features, 2);
        let plan = model.plan(1e-6).unwrap();
        for samples in [135, 136, 137, 272, 273, 680, 681, 700] {
            assert!(model.difference(&plan, &model.samples(samples)) <= plan.error(), "{samples}");
        }
    }

    #[test]
    fn no_polynomial_is_used_twice() {
        // with the same key, two messages under one polynomial would reveal their difference
        let (features, primes) = (30, 2);
        let mut seen = std::collections::HashSet::new();
        for (g, f, p) in (0..9).flat_map(|g| (0..features).flat_map(move |f| (0..primes).map(move |p| (g, f, p)))) {
            assert!(seen.insert(stream(g, features, f, primes, p)));
        }
        // equal samples in different groups have unrelated ciphertexts
        let model = Model::new(features, 1);
        let request = model.plan(1e-6).unwrap().client().encrypt(&vec![model.lower.clone(); 137]).unwrap();
        let (first, second) = (&request.values[0][..features], &request.values[0][136 * features..]);
        let q = plan_modulus(&model);
        let near = |x: u64, y: u64| x.abs_diff(y).min(q - x.abs_diff(y)) < 1 << 20;
        assert!(first.iter().zip(second).filter(|&(&x, &y)| near(x, y)).count() == 0);
    }

    fn plan_modulus(model: &Model) -> u64 {
        model.plan(1e-6).unwrap().spec.ring.tables()[0].modulus().value()
    }

    #[test]
    fn the_bound_holds_when_the_inputs_have_a_small_scale() {
        // a large intercept takes the room of the inputs: the encryption errors are not small next to them
        let features = 40;
        let model = Model {
            weights: vec![vec![1.0; features]],
            intercepts: vec![1e10],
            lower: vec![-1.0; features],
            upper: vec![1.0; features],
        };
        let plan = model.plan(20.0).unwrap();
        let (input_error, scale) = (0.5 * 40.0 + 8.0 * SIGMA * 40_f64.sqrt(), plan.spec.input_scale);
        let weight_error = 0.5 * 40.0 * (1.0 + 8.0 * SIGMA / scale) + 0.5;
        let expected = input_error / scale + weight_error / plan.spec.weight_scale;
        assert!(scale < 2552.0 && (plan.error() / expected - 1.0).abs() < 1e-9, "{scale}");
        assert!(model.difference(&plan, &model.samples(300)) <= plan.error());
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
        assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() <= 2.0 * plan.error()));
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
        assert!((right[0] - wrong[0]).abs() > 1e-3);
    }

    #[test]
    fn malformed_data_is_refused() {
        let model = Model::new(4, 1);
        let plan = model.plan(1e-6).unwrap();
        let (client, server) = (plan.client(), plan.server());
        assert!(client.encrypt(&[]).is_err());
        assert!(client.encrypt(&[vec![0.0; 3]]).is_err());
        assert!(client.encrypt(&[vec![f64::NAN; 4]]).is_err());
        let elsewhere = model.plan(1e-6).unwrap();
        assert!(elsewhere.server().run(&client.encrypt(&model.samples(2)).unwrap()).is_err());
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

    #[test]
    fn stored_and_sent_objects_give_the_same_scores() {
        for (features, outputs, samples, precision) in [(30, 1, 1, 1e-2), (7, 3, 700, 1e-6)] {
            let model = Model::new(features, outputs);
            let plan = model.plan(precision).unwrap();
            let x = model.samples(samples);
            let client = Spec::from_bytes(&plan.spec().to_bytes()).unwrap().client();
            let request = client.encrypt(&x).unwrap();
            let server = Server::from_bytes(&plan.server().to_bytes()).unwrap();
            let response = server.run(&Request::from_bytes(&request.to_bytes()).unwrap()).unwrap();
            let same_client = Client::from_bytes(&client.to_bytes()).unwrap();
            let scores = same_client.decrypt(&Response::from_bytes(&response.to_bytes()).unwrap()).unwrap();
            let direct = client.decrypt(&plan.server().run(&request).unwrap()).unwrap();
            assert_eq!(scores, direct);
        }
    }

    #[test]
    fn requests_are_small() {
        let model = Model::new(30, 1);
        let client = model.plan(1e-6).unwrap().client();
        // 30 values of 100 bits, a seed, the identification of the model and the sizes
        assert_eq!(client.encrypt(&model.samples(1)).unwrap().to_bytes().len(), 6 + 16 + 32 + 8 + 9 + 2 * 188);
    }

    #[test]
    fn damaged_bytes_never_panic() {
        let model = Model::new(5, 2);
        let plan = model.plan(1e-6).unwrap();
        let (client, server) = (plan.client(), plan.server());
        let request = client.encrypt(&model.samples(3)).unwrap();
        let response = server.run(&request).unwrap();
        let objects = [
            plan.spec().to_bytes(),
            client.to_bytes().to_vec(),
            server.to_bytes(),
            request.to_bytes(),
            response.to_bytes(),
        ];
        let read = |kind: usize, data: &[u8]| match kind {
            0 => Spec::from_bytes(data).is_ok(),
            1 => Client::from_bytes(data).is_ok(),
            2 => Server::from_bytes(data).is_ok(),
            3 => Request::from_bytes(data).is_ok_and(|r| server.run(&r).is_ok()),
            _ => Response::from_bytes(data).is_ok_and(|r| client.decrypt(&r).is_ok()),
        };
        for (kind, data) in objects.iter().enumerate() {
            assert!(read(kind, data));
            let step = data.len().div_ceil(60);
            assert!((0..data.len()).step_by(step).all(|cut| !read(kind, &data[..cut])));
            assert!(!read(kind, &[data.as_slice(), &[0]].concat()));
            for i in (0..data.len().min(140)).chain((140..data.len()).step_by(step)) {
                for flip in [0x01, 0x80, 0xff] {
                    let mut bad = data.clone();
                    bad[i] ^= flip;
                    read(kind, &bad); // may be refused or not, but must return
                }
            }
        }
    }
}
