//! Encryption, decryption and the operations on ciphertexts.
//!
//! Every ciphertext of a level has the scale of that level. The operations with a product take whole sums, so that a
//! sum costs one relinearization and one rescaling however many products it has.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use zeroize::Zeroizing;

use super::context::Context;
use super::integers::{Integers, Masks};
use super::keys::{EvaluationKeys, Rotation, Secret, SwitchKey, errors, uniform};
use super::memory::Rows;
use crate::modulus::Modulus;
use crate::sample::Seed;

/// An encrypted vector: `c0 + c1 s` is the message times the scale of its level.
#[derive(Clone)]
pub struct Ciphertext {
    pub(super) level: usize,
    pub(super) c0: Rows,
    pub(super) c1: Rows,
    /// What generates `c1`, for a ciphertext that was just encrypted.
    pub(super) seed: Option<Seed>,
}

impl Ciphertext {
    /// Products that can still follow one another.
    pub fn level(&self) -> usize {
        self.level
    }
}

/// An encoded vector that is not secret.
#[derive(Clone)]
pub struct Plain {
    pub(super) form: Form,
    pub(super) level: usize,
}

/// What an encoded vector holds.
#[derive(Clone)]
pub(super) enum Form {
    /// The transformed polynomial, ready to be used many times.
    Rows(Rows),
    /// Its coefficients, which take much less memory. Each operation transforms the row that it needs, when it needs it.
    Coefficients(Integers),
}

impl Plain {
    /// The level of the operations that it is for.
    pub fn level(&self) -> usize {
        self.level
    }

    /// The rows, if they are transformed.
    pub(super) fn rows(&self) -> Option<&[u64]> {
        match &self.form {
            Form::Rows(rows) => Some(rows),
            Form::Coefficients(_) => None,
        }
    }
}

impl std::fmt::Debug for Plain {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Plain(level {})", self.level)
    }
}

/// A public weight of a sum.
#[derive(Clone, Copy, Debug)]
pub enum Weight<'a> {
    /// The same weight for every slot.
    Number(f64),
    /// One weight for each slot, encoded at the level of the sum. The term must have that level too.
    Vector(&'a Plain),
}

/// Why an operation is not possible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The computation is deeper than its parameters.
    NoLevelLeft,
    /// The keys do not have this rotation.
    NoRotation(usize),
    /// A public vector was encoded for another level.
    OtherLevel,
    /// A public number is not finite, or too large for the parameters.
    BadNumber,
    /// The vectors are not the ones that were packed.
    OtherPacking,
    /// Another thread asked the program to stop.
    Stopped,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoLevelLeft => write!(f, "the computation is deeper than its parameters allow"),
            Self::NoRotation(k) => write!(f, "there is no key to rotate by {k} slots at this level"),
            Self::OtherLevel => write!(f, "the vector was encoded for another level"),
            Self::BadNumber => write!(f, "a number is too large or not finite"),
            Self::OtherPacking => write!(f, "the ciphertexts do not hold this number of vectors"),
            Self::Stopped => write!(f, "the computation was stopped"),
        }
    }
}

impl std::error::Error for Error {}

/// The nearest integer to a scaled public number.
fn integer(x: f64) -> Result<i128, Error> {
    if x.abs() < 2_f64.powi(100) { Ok(x.round() as i128) } else { Err(Error::BadNumber) }
}

/// Slots of the blocks in which sums of 128-bit products are accumulated.
const BLOCK: usize = 512;

/// Row `i` of the weight of each term, or `None` for a number. `transformed` are the rows that
/// [`Context::transformed_rows`] gives for the vectors that hold coefficients.
pub(super) fn vector_rows<'a>(
    terms: &[(&Ciphertext, Weight<'a>)],
    transformed: &'a [u64],
    i: usize,
    n: usize,
) -> Vec<Option<&'a [u64]>> {
    let mut transformed = transformed.chunks_exact(n);
    let row = |(_, w): &(&Ciphertext, Weight<'a>)| match w {
        Weight::Number(_) => None,
        Weight::Vector(p) => p.rows().map(|rows| &rows[i * n..(i + 1) * n]).or_else(|| transformed.next()),
    };
    terms.iter().map(row).collect()
}

impl Context {
    /// Encrypts at the top level. Missing slots are zero.
    pub fn encrypt(&self, secret: &Secret, slots: &[f64]) -> Ciphertext {
        self.encrypt_integers(secret, self.integers(slots, self.scale(self.top())))
    }

    /// Encrypts the coefficients of a polynomial, already scaled, at the top level.
    pub(super) fn encrypt_integers(&self, secret: &Secret, mut x: Integers) -> Ciphertext {
        let level = self.top();
        let count = self.count(level);
        let (seed, noise) = (Seed::random(), Seed::random());
        let c1 = uniform(self, &seed, 0, count);
        x.add(&errors(self, &noise, 0));
        let mut c0 = Rows::unspecified(c1.len());
        self.transform(&x, Some(&Masks { a: &c1, s: &secret.rows, plain: None }), &mut c0);
        Ciphertext { level, c0, c1, seed: Some(seed) }
    }

    /// The slots of a ciphertext.
    pub fn decrypt(&self, secret: &Secret, x: &Ciphertext) -> Vec<f64> {
        let n = self.size();
        let count = self.rows_to_decrypt(self.count(x.level));
        let mut rows = Zeroizing::new(x.c0[..count * n].to_vec());
        self.for_rows(&mut rows, |i, row| {
            let (m, at) = (self.tables()[i].modulus(), i * n..(i + 1) * n);
            for ((x, &c), &s) in row.iter_mut().zip(&x.c1[at.clone()]).zip(&secret.rows[at]) {
                *x = m.add(*x, m.mul(c, s));
            }
        });
        self.embedding.slot_values(&Zeroizing::new(self.centered(&rows)), self.scale(x.level))
    }

    /// Encodes a public vector for the operations at `level`.
    pub fn encode(&self, slots: &[f64], level: usize) -> Plain {
        Plain { form: Form::Rows(self.transform_slots(slots, self.scale(level), self.count(level))), level }
    }

    /// [`Context::encode`] on this thread only.
    pub(super) fn encode_here(&self, slots: &[f64], level: usize) -> Plain {
        let (n, x) = (self.size(), self.integers(slots, self.scale(level)));
        let (mut rows, mut buffer) = (Rows::unspecified(self.count(level) * n), Rows::unspecified(n));
        rows.chunks_exact_mut(n)
            .enumerate()
            .for_each(|(i, row)| self.transform_row((i, i), &x, None, &mut buffer, row));
        Plain { form: Form::Rows(rows), level }
    }

    /// [`Context::encode`] for a vector that is used once: each operation transforms it, one row at a time.
    pub(super) fn encode_coefficients(&self, slots: &[f64], level: usize) -> Plain {
        Plain { form: Form::Coefficients(self.integers(slots, self.scale(level))), level }
    }

    /// Row `i` of the vectors of the terms that hold coefficients, one after the other.
    pub(super) fn transformed_rows(&self, terms: &[(&Ciphertext, Weight)], i: usize) -> Rows {
        let n = self.size();
        let coefficients: Vec<_> = terms
            .iter()
            .filter_map(|(_, w)| match w {
                Weight::Vector(Plain { form: Form::Coefficients(x), .. }) => Some(x),
                _ => None,
            })
            .collect();
        let mut out = Rows::unspecified(coefficients.len() * n);
        if !coefficients.is_empty() {
            let mut buffer = Rows::unspecified(n);
            for (x, out) in coefficients.into_iter().zip(out.chunks_exact_mut(n)) {
                self.transform_row((i, i), x, None, &mut buffer, out);
            }
        }
        out
    }

    fn map(&self, x: &Ciphertext, f: impl Fn(usize, &mut [u64], &mut [u64]) + Sync + Send) -> Ciphertext {
        let (mut c0, mut c1) = (x.c0.clone(), x.c1.clone());
        self.for_row_pairs(&mut c0, &mut c1, f);
        Ciphertext { level: x.level, c0, c1, seed: None }
    }

    /// Both ciphertexts at the lower of their levels.
    fn aligned(&self, x: &Ciphertext, y: &Ciphertext) -> Result<(Ciphertext, Ciphertext), Error> {
        let level = x.level.min(y.level);
        Ok((self.at_level(x, level)?, self.at_level(y, level)?))
    }

    /// `x` at a lower level, with the exact scale of that level.
    pub fn at_level(&self, x: &Ciphertext, level: usize) -> Result<Ciphertext, Error> {
        if level == x.level {
            return Ok(x.clone());
        }
        if level > x.level {
            return Err(Error::NoLevelLeft);
        }
        self.weighted_sum(&[(x, Weight::Number(1.0))], level + 1)
    }

    /// `x + y`.
    pub fn add(&self, x: &Ciphertext, y: &Ciphertext) -> Result<Ciphertext, Error> {
        if x.level != y.level {
            let (x, y) = self.aligned(x, y)?;
            return self.add(&x, &y);
        }
        let n = self.size();
        Ok(self.map(x, |i, c0, c1| {
            let (m, at) = (self.tables()[i].modulus(), i * n..(i + 1) * n);
            c0.iter_mut().zip(&y.c0[at.clone()]).for_each(|(a, &b)| *a = m.add(*a, b));
            c1.iter_mut().zip(&y.c1[at]).for_each(|(a, &b)| *a = m.add(*a, b));
        }))
    }

    /// `x - y`.
    pub fn sub(&self, x: &Ciphertext, y: &Ciphertext) -> Result<Ciphertext, Error> {
        if x.level != y.level {
            let (x, y) = self.aligned(x, y)?;
            return self.sub(&x, &y);
        }
        let n = self.size();
        Ok(self.map(x, |i, c0, c1| {
            let (m, at) = (self.tables()[i].modulus(), i * n..(i + 1) * n);
            c0.iter_mut().zip(&y.c0[at.clone()]).for_each(|(a, &b)| *a = m.sub(*a, b));
            c1.iter_mut().zip(&y.c1[at]).for_each(|(a, &b)| *a = m.sub(*a, b));
        }))
    }

    /// `-x`.
    pub fn neg(&self, x: &Ciphertext) -> Ciphertext {
        self.map(x, |i, c0, c1| {
            let m = self.tables()[i].modulus();
            c0.iter_mut().chain(c1).for_each(|a| *a = m.neg(*a));
        })
    }

    /// `x + value`, the same public value in every slot.
    pub fn add_number(&self, x: &Ciphertext, value: f64) -> Result<Ciphertext, Error> {
        let value = integer(value * self.scale(x.level))?;
        let mut out = x.clone();
        out.seed = None;
        self.for_rows(&mut out.c0, |i, row| {
            let m = self.tables()[i].modulus();
            let v = m.from_integer(value);
            row.iter_mut().for_each(|a| *a = m.add(*a, v));
        });
        Ok(out)
    }

    /// `x + y`, with `y` encoded at the level of `x`.
    pub fn add_plain(&self, x: &Ciphertext, y: &Plain) -> Result<Ciphertext, Error> {
        self.with_plain(x, y, |m, a, b| m.add(a, b))
    }

    /// `x - y`, with `y` encoded at the level of `x`.
    pub fn sub_plain(&self, x: &Ciphertext, y: &Plain) -> Result<Ciphertext, Error> {
        self.with_plain(x, y, |m, a, b| m.sub(a, b))
    }

    fn with_plain(
        &self,
        x: &Ciphertext,
        y: &Plain,
        f: impl Fn(Modulus, u64, u64) -> u64 + Sync + Send,
    ) -> Result<Ciphertext, Error> {
        if y.level != x.level {
            return Err(Error::OtherLevel);
        }
        let (n, mut out) = (self.size(), x.clone());
        out.seed = None;
        self.for_rows(&mut out.c0, |i, row| {
            let m = self.tables()[i].modulus();
            let transformed;
            let y = match &y.form {
                Form::Rows(rows) => &rows[i * n..],
                Form::Coefficients(y) => {
                    let mut rows = Rows::unspecified(n);
                    self.transform_row((i, i), y, None, &mut Rows::unspecified(n), &mut rows);
                    transformed = rows;
                    &transformed[..]
                }
            };
            row.iter_mut().zip(y).for_each(|(a, &b)| *a = f(m, *a, b));
        });
        Ok(out)
    }

    /// The sum of `weight * x`, computed at `level > 0`; the result is one level lower. Terms may come from any level
    /// from there up: the weights absorb the differences of scale.
    pub fn weighted_sum(&self, terms: &[(&Ciphertext, Weight)], level: usize) -> Result<Ciphertext, Error> {
        let numbers = self.numbers(terms, level)?;
        let [c0, c1] = if self.has_vectors() {
            self.weighted_sum_with_vectors(terms, &numbers, level)
        } else {
            let [mut c0, mut c1] = self.weighted_rows(terms, &numbers, level);
            rayon::join(|| self.rescale(&mut c0, level), || self.rescale(&mut c1, level));
            [c0, c1]
        };
        Ok(Ciphertext { level: level - 1, c0, c1, seed: None })
    }

    /// The weights that are numbers, times the scale that they need at `level`. It also absorbs the difference of scale
    /// of the terms from other levels.
    fn numbers(&self, terms: &[(&Ciphertext, Weight)], level: usize) -> Result<Vec<i128>, Error> {
        if level == 0 || terms.iter().any(|(x, _)| x.level < level) {
            return Err(Error::NoLevelLeft);
        }
        let scale = self.scale(level);
        let number = |&(x, w): &(&Ciphertext, Weight)| match w {
            Weight::Number(w) => integer(w * scale * (scale / self.scale(x.level))),
            Weight::Vector(p) if p.level == level && x.level == level => Ok(0),
            Weight::Vector(_) => Err(Error::OtherLevel),
        };
        terms.iter().map(number).collect()
    }

    /// The sum of the terms times their weights, not divided yet.
    fn weighted_rows(&self, terms: &[(&Ciphertext, Weight)], numbers: &[i128], level: usize) -> [Rows; 2] {
        let (n, count) = (self.size(), self.count(level));
        let (mut c0, mut c1) = (Rows::unspecified(count * n), Rows::unspecified(count * n));
        self.for_row_pairs(&mut c0, &mut c1, |i, r0, r1| {
            let (m, wide) = (self.tables()[i].modulus(), self.wide(i));
            let numbers: Vec<u64> = numbers.iter().map(|&w| m.from_integer(w)).collect();
            let transformed = self.transformed_rows(terms, i);
            let vectors = vector_rows(terms, &transformed, i, n);
            for (b, (r0, r1)) in r0.chunks_mut(BLOCK).zip(r1.chunks_mut(BLOCK)).enumerate() {
                let at = i * n + b * BLOCK..i * n + b * BLOCK + r0.len();
                let (mut s0, mut s1) = ([0_u128; BLOCK], [0_u128; BLOCK]);
                let within = b * BLOCK..b * BLOCK + r0.len();
                for (((x, _), vector), &number) in terms.iter().zip(&vectors).zip(&numbers) {
                    let values = x.c0[at.clone()].iter().zip(&x.c1[at.clone()]);
                    let sums = s0.iter_mut().zip(&mut s1).zip(values);
                    match vector {
                        None => sums.for_each(|((s0, s1), (&x0, &x1))| {
                            *s0 += u128::from(x0) * u128::from(number);
                            *s1 += u128::from(x1) * u128::from(number);
                        }),
                        Some(row) => {
                            sums.zip(&row[within.clone()]).for_each(|(((s0, s1), (&x0, &x1)), &w)| {
                                *s0 += u128::from(x0) * u128::from(w);
                                *s1 += u128::from(x1) * u128::from(w);
                            });
                        }
                    }
                }
                r0.iter_mut().zip(&s0).for_each(|(r, &s)| *r = wide.reduce(s));
                r1.iter_mut().zip(&s1).for_each(|(r, &s)| *r = wide.reduce(s));
            }
        });
        [c0, c1]
    }

    /// The sum of the products of pairs of ciphertexts, one level below the lowest of them.
    pub fn sum_of_products(
        &self,
        keys: &EvaluationKeys,
        terms: &[(&Ciphertext, &Ciphertext)],
    ) -> Result<Ciphertext, Error> {
        let level = terms.iter().map(|(x, y)| x.level.min(y.level)).min().expect("a sum has at least one term");
        self.sum(keys, terms, &[], level)
    }

    /// The sum of the products of pairs of ciphertexts and of terms with public weights, computed at `level`. The result
    /// is one level lower. The whole sum has the cost of one relinearization and one division, whatever its length.
    pub fn sum(
        &self,
        keys: &EvaluationKeys,
        products: &[(&Ciphertext, &Ciphertext)],
        terms: &[(&Ciphertext, Weight)],
        level: usize,
    ) -> Result<Ciphertext, Error> {
        if products.is_empty() {
            return self.weighted_sum(terms, level);
        }
        let numbers = self.numbers(terms, level)?;
        let levels = || products.iter().flat_map(|(x, y)| [x.level, y.level]);
        if level == 0 || levels().any(|l| l < level) {
            return Err(Error::NoLevelLeft);
        }
        if levels().any(|l| l > level) {
            // each ciphertext once, however many products it is in
            let mut lowered: BTreeMap<*const Ciphertext, Ciphertext> = BTreeMap::new();
            for x in products.iter().flat_map(|&(x, y)| [x, y]).filter(|x| x.level > level) {
                if let Entry::Vacant(entry) = lowered.entry(x) {
                    entry.insert(self.at_level(x, level)?);
                }
            }
            let at = |x| lowered.get(&std::ptr::from_ref(x)).unwrap_or(x);
            let pairs: Vec<_> = products.iter().map(|&(x, y)| (at(x), at(y))).collect();
            return self.sum(keys, &pairs, terms, level);
        }
        let (n, count) = (self.size(), self.count(level));
        // d0 + d1 s + d2 s^2
        if self.has_vectors() {
            let [d0, d1, d2] = &self.products_with_vectors(products, terms, &numbers, count);
            let [c0, c1] = self.relinearize_with_vectors([d0, d1, d2], level, &keys.relinearization);
            return Ok(Ciphertext { level: level - 1, c0, c1, seed: None });
        }
        let mut d = Rows::unspecified(3 * count * n);
        let (d01, d2) = d.split_at_mut(2 * count * n);
        let (d0, d1) = d01.split_at_mut(count * n);
        self.for_row_pairs(d2, d0, |i, r2, r0| self.products_row(products, i, r2, r0));
        self.for_rows(d1, |i, row| self.cross_row(products, i, row));
        if !terms.is_empty() {
            let [t0, t1] = self.weighted_rows(terms, &numbers, level);
            self.for_row_pairs(d0, d1, |i, r0, r1| {
                let m = self.tables()[i].modulus();
                r0.iter_mut().zip(&t0[i * n..]).for_each(|(x, &y)| *x = m.add(*x, y));
                r1.iter_mut().zip(&t1[i * n..]).for_each(|(x, &y)| *x = m.add(*x, y));
            });
        }
        let [mut c0, mut c1] = self.switch(d2, level, &keys.relinearization);
        let add = |c: &mut [u64], d: &[u64]| {
            self.for_rows(&mut c[..count * n], |i, row| {
                let (m, p) = (self.tables()[i].modulus(), self.special_product()[i]);
                row.iter_mut().zip(&d[i * n..]).for_each(|(x, &y)| *x = m.add(*x, m.mul_factor(y, p)));
            });
        };
        add(&mut c0, d0);
        add(&mut c1, d1);
        rayon::join(|| self.lower_and_rescale(&mut c0, level), || self.lower_and_rescale(&mut c1, level));
        Ok(Ciphertext { level: level - 1, c0, c1, seed: None })
    }

    fn products_row(&self, terms: &[(&Ciphertext, &Ciphertext)], i: usize, r2: &mut [u64], r0: &mut [u64]) {
        let (n, wide) = (self.size(), self.wide(i));
        for (b, (r2, r0)) in r2.chunks_mut(BLOCK).zip(r0.chunks_mut(BLOCK)).enumerate() {
            let at = i * n + b * BLOCK..i * n + b * BLOCK + r0.len();
            let (mut s0, mut s2) = ([0_u128; BLOCK], [0_u128; BLOCK]);
            for (x, y) in terms {
                let zeros = x.c0[at.clone()].iter().zip(&y.c0[at.clone()]);
                s0.iter_mut().zip(zeros).for_each(|(s, (&a, &b))| *s += u128::from(a) * u128::from(b));
                let ones = x.c1[at.clone()].iter().zip(&y.c1[at.clone()]);
                s2.iter_mut().zip(ones).for_each(|(s, (&a, &b))| *s += u128::from(a) * u128::from(b));
            }
            r0.iter_mut().zip(&s0).for_each(|(r, &s)| *r = wide.reduce(s));
            r2.iter_mut().zip(&s2).for_each(|(r, &s)| *r = wide.reduce(s));
        }
    }

    fn cross_row(&self, terms: &[(&Ciphertext, &Ciphertext)], i: usize, row: &mut [u64]) {
        let (n, wide) = (self.size(), self.wide(i));
        for (b, row) in row.chunks_mut(BLOCK).enumerate() {
            let at = i * n + b * BLOCK..i * n + b * BLOCK + row.len();
            let mut sums = [0_u128; BLOCK];
            for (x, y) in terms {
                let one = x.c0[at.clone()].iter().zip(&y.c1[at.clone()]);
                if std::ptr::eq(*x, *y) {
                    sums.iter_mut().zip(one).for_each(|(s, (&a, &b))| *s += u128::from(2 * a) * u128::from(b));
                    continue;
                }
                let other = x.c1[at.clone()].iter().zip(&y.c0[at.clone()]);
                for ((s, (&a, &b)), (&c, &d)) in sums.iter_mut().zip(one).zip(other) {
                    *s += u128::from(a) * u128::from(b) + u128::from(c) * u128::from(d);
                }
            }
            row.iter_mut().zip(&sums).for_each(|(r, &s)| *r = wide.reduce(s));
        }
    }

    /// `P d t` under the new secret, over the primes of the level and the special ones, where `t` is the old secret.
    fn switch(&self, d: &[u64], level: usize, key: &SwitchKey) -> [Rows; 2] {
        key.expand(self);
        let (n, count) = (self.size(), self.count(level));
        let mut coefficients = Rows::copied(d);
        self.for_rows(&mut coefficients, |i, row| self.tables()[i].inverse(row));
        let prepare = |digit: std::ops::Range<usize>| {
            let rows: Vec<&[u64]> = coefficients[digit.start * n..digit.end * n].chunks_exact(n).collect();
            let prepared = self.raise(&digit).prepare(&rows);
            (digit, prepared)
        };
        let digits: Vec<_> = self.digits(count).into_iter().map(prepare).collect();
        let total = count + self.chain().special.len();
        let (mut c0, mut c1) = (Rows::unspecified(total * n), Rows::unspecified(total * n));
        self.for_row_pairs(&mut c0, &mut c1, |row, r0, r1| {
            let i = self.table_of_row(row, count);
            let k = key.row(row, count);
            let (table, wide, at) = (&self.tables()[i], self.wide(i), k * n..(k + 1) * n);
            let (mut raised, mut s0, mut s1) = (vec![0; n], vec![0_u128; n], vec![0_u128; n]);
            for ((digit, prepared), part) in digits.iter().zip(&key.parts) {
                let values = if digit.contains(&row) {
                    &d[row * n..(row + 1) * n]
                } else {
                    self.raise(digit).write(prepared, i, &mut raised);
                    table.forward(&mut raised);
                    &raised
                };
                let keys = part.b[at.clone()].iter().zip(&part.a()[at.clone()]);
                for (((s0, s1), &x), (&b, &a)) in s0.iter_mut().zip(&mut s1).zip(values).zip(keys) {
                    *s0 += u128::from(x) * u128::from(b);
                    *s1 += u128::from(x) * u128::from(a);
                }
            }
            r0.iter_mut().zip(&s0).for_each(|(r, &s)| *r = wide.reduce(s));
            r1.iter_mut().zip(&s1).for_each(|(r, &s)| *r = wide.reduce(s));
        });
        [c0, c1]
    }

    /// `x` under the key that the permutation of `rotation` turns into the secret key.
    pub(super) fn before_rotation(&self, x: &Ciphertext, rotation: &Rotation) -> [Rows; 2] {
        if self.has_vectors() {
            return self.switch_with_vectors(x, &rotation.key);
        }
        let [mut s0, mut s1] = self.switch(&x.c1, x.level, &rotation.key);
        rayon::join(|| self.lower(&mut s0, x.level), || self.lower(&mut s1, x.level));
        self.for_rows(&mut s0, |i, row| {
            let m = self.tables()[i].modulus();
            row.iter_mut().zip(&x.c0[i * self.size()..]).for_each(|(s, &x)| *s = m.add(*s, x));
        });
        [s0, s1]
    }

    /// Rotates the slots to the left by `k` positions.
    pub fn rotate(&self, keys: &EvaluationKeys, x: &Ciphertext, k: usize) -> Result<Ciphertext, Error> {
        let k = k % self.slots();
        if k == 0 {
            return Ok(x.clone());
        }
        let rotation = keys.rotation(x.level, k)?;
        let [s0, s1] = self.before_rotation(x, rotation);
        let n = self.size();
        let (mut c0, mut c1) = (Rows::unspecified(s0.len()), Rows::unspecified(s0.len()));
        self.for_row_pairs(&mut c0, &mut c1, |i, r0, r1| {
            let (s0, s1) = (&s0[i * n..(i + 1) * n], &s1[i * n..(i + 1) * n]);
            for ((r0, r1), &j) in r0.iter_mut().zip(r1).zip(&rotation.order) {
                (*r0, *r1) = (s0[j as usize], s1[j as usize]);
            }
        });
        Ok(Ciphertext { level: x.level, c0, c1, seed: None })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ckks::chain::Shape;
    use crate::ckks::keys::Step;

    struct Setup {
        c: Context,
        s: Secret,
        keys: EvaluationKeys,
        x: Vec<f64>,
        y: Vec<f64>,
    }

    fn setup(depth: usize, scale_bits: u32, (special, special_bits): (usize, u32)) -> Setup {
        let c =
            Context::new(Shape { n: 1 << 11, depth, scale_bits, base_bits: 60, special, special_bits }, None).unwrap();
        let s = Secret::random(&c);
        let keys = EvaluationKeys::new(&c, &s, &c.steps(&[1, 5, 1023]));
        let x = (0..c.slots()).map(|i| (i as f64 * 0.37).sin()).collect();
        let y = (0..c.slots()).map(|i| (i as f64 * 0.11).cos() * 1.5).collect();
        Setup { c, s, keys, x, y }
    }

    #[track_caller]
    fn check(t: &Setup, got: &Ciphertext, tolerance: f64, expected: impl Fn(usize) -> f64) {
        let got = t.c.decrypt(&t.s, got);
        let error = got.iter().enumerate().map(|(i, g)| (g - expected(i)).abs()).fold(0.0, f64::max);
        assert!(error < tolerance, "error {error:e}");
    }

    #[test]
    fn additions_and_constants() {
        let t = setup(3, 40, (1, 50));
        let (x, y) = (t.c.encrypt(&t.s, &t.x), t.c.encrypt(&t.s, &t.y));
        check(&t, &x, 1e-8, |i| t.x[i]);
        check(&t, &t.c.add(&x, &y).unwrap(), 1e-8, |i| t.x[i] + t.y[i]);
        check(&t, &t.c.sub(&x, &y).unwrap(), 1e-8, |i| t.x[i] - t.y[i]);
        check(&t, &t.c.neg(&x), 1e-8, |i| -t.x[i]);
        check(&t, &t.c.add_number(&x, -2.5).unwrap(), 1e-8, |i| t.x[i] - 2.5);
        for bad in [f64::NAN, f64::INFINITY, 1e30] {
            assert_eq!(t.c.add_number(&x, bad).err(), Some(Error::BadNumber));
            assert_eq!(t.c.weighted_sum(&[(&x, Weight::Number(bad))], 3).err(), Some(Error::BadNumber));
        }
    }

    #[test]
    fn factors_from_higher_levels() {
        let t = setup(3, 40, (1, 50));
        let (x, y) = (t.c.encrypt(&t.s, &t.x), t.c.encrypt(&t.s, &t.y));
        let low = t.c.at_level(&y, 1).unwrap();
        let sum = t.c.sum_of_products(&t.keys, &[(&x, &x), (&x, &low), (&low, &y)]).unwrap();
        assert_eq!(sum.level(), 0);
        check(&t, &sum, 1e-7, |i| t.x[i] * t.x[i] + t.x[i] * t.y[i] + t.y[i] * t.y[i]);
        let y = t.c.encode(&t.y, 3);
        check(&t, &t.c.add_plain(&x, &y).unwrap(), 1e-8, |i| t.x[i] + t.y[i]);
        check(&t, &t.c.sub_plain(&x, &y).unwrap(), 1e-8, |i| t.x[i] - t.y[i]);
    }

    #[test]
    fn products_down_to_the_last_level() {
        for (depth, scale_bits, special) in
            [(1, 45, (1, 50)), (5, 40, (1, 41)), (5, 40, (2, 50)), (6, 50, (3, 50)), (6, 35, (2, 43)), (6, 35, (5, 50))]
        {
            let t = setup(depth, scale_bits, special);
            let (mut x, y) = (t.c.encrypt(&t.s, &t.x), t.c.encrypt(&t.s, &t.y));
            for k in 1..=depth {
                x = t.c.sum_of_products(&t.keys, &[(&x, &y)]).unwrap();
                assert_eq!(x.level(), depth - k);
                check(&t, &x, 2e4 * 1.5_f64.powi(k as i32) / f64::from(scale_bits).exp2(), |i| {
                    t.x[i] * t.y[i].powi(k as i32)
                });
            }
            assert_eq!(t.c.sum_of_products(&t.keys, &[(&x, &y)]).err(), Some(Error::NoLevelLeft));
        }
    }

    #[test]
    fn sums_mix_levels() {
        let t = setup(4, 40, (2, 50));
        let (x, y) = (t.c.encrypt(&t.s, &t.x), t.c.encrypt(&t.s, &t.y));
        let square = t.c.sum_of_products(&t.keys, &[(&x, &x)]).unwrap();
        let sum = t.c.sum_of_products(&t.keys, &[(&x, &y), (&square, &x), (&y, &y)]).unwrap();
        check(&t, &sum, 1e-7, |i| t.x[i] * t.y[i] + t.x[i].powi(3) + t.y[i] * t.y[i]);
        let weighted = [(&x, Weight::Number(0.5)), (&square, Weight::Number(-3.0)), (&y, Weight::Number(100.0))];
        check(&t, &t.c.weighted_sum(&weighted, 3).unwrap(), 1e-6, |i| {
            0.5 * t.x[i] - 3.0 * t.x[i].powi(2) + 100.0 * t.y[i]
        });
        let p = t.c.encode(&t.y, 3);
        let terms = [(&x, Weight::Number(-2.0)), (&square, Weight::Vector(&p))];
        check(&t, &t.c.sum(&t.keys, &[(&square, &square), (&x, &square)], &terms, 3).unwrap(), 1e-7, |i| {
            t.x[i].powi(4) + t.x[i].powi(3) - 2.0 * t.x[i] + t.x[i].powi(2) * t.y[i]
        });
        let (p, q) = (t.c.encode(&t.x, 4), t.c.encode(&t.y, 4));
        let vectors = [(&x, Weight::Vector(&p)), (&y, Weight::Vector(&q))];
        check(&t, &t.c.weighted_sum(&vectors, 4).unwrap(), 1e-7, |i| t.x[i].powi(2) + t.y[i].powi(2));
        check(&t, &t.c.add(&x, &sum).unwrap(), 1e-7, |i| t.x[i] + t.x[i] * t.y[i] + t.x[i].powi(3) + t.y[i] * t.y[i]);
    }

    #[test]
    fn rotations_at_every_level() {
        let t = setup(3, 40, (2, 50));
        let mut x = t.c.encrypt(&t.s, &t.x);
        for level in (0..=3).rev() {
            for k in [0, 1, 5, 1023] {
                check(&t, &t.c.rotate(&t.keys, &x, k).unwrap(), 1e-7, |i| t.x[(i + k) % 1024]);
            }
            if level > 0 {
                x = t.c.at_level(&x, level - 1).unwrap();
            }
        }
        assert_eq!(t.c.rotate(&t.keys, &x, 2).err(), Some(Error::NoRotation(2)));
    }

    #[test]
    fn smaller_keys_for_lower_levels() {
        // one, two and three primes in a digit, so that levels end inside of one
        for special in [(1, 50), (2, 50), (3, 50)] {
            let t = setup(6, 45, special);
            let mut integers = Context::from_chain(t.c.chain().clone());
            integers.without_vectors();
            let x = t.c.encrypt(&t.s, &t.x);
            for level in 0..6 {
                let keys = EvaluationKeys::new(&t.c, &t.s, &[Step { by: 5, level }, Step { by: 7, level: 99 }]);
                assert!(keys.steps().eq([Step { by: 5, level }, Step { by: 7, level: 6 }]));
                for lower in 0..=level {
                    let low = t.c.at_level(&x, lower).unwrap();
                    let y = t.c.rotate(&keys, &low, 5).unwrap();
                    check(&t, &y, 1e-7, |i| t.x[(i + 5) % 1024]);
                    let other = integers.rotate(&keys, &low, 5).unwrap();
                    assert!(y.c0[..] == other.c0[..] && y.c1[..] == other.c1[..]);
                }
                let high = t.c.at_level(&x, level + 1).unwrap();
                assert_eq!(t.c.rotate(&keys, &high, 5).err(), Some(Error::NoRotation(5)));
                check(&t, &t.c.rotate(&keys, &x, 7).unwrap(), 1e-7, |i| t.x[(i + 7) % 1024]);
            }
        }
    }

    #[test]
    fn vectors_and_integers_agree() {
        for (depth, scale_bits, special) in [(3, 40, (1, 50)), (5, 50, (2, 50)), (9, 35, (4, 50)), (9, 35, (2, 36))] {
            let t = setup(depth, scale_bits, special);
            let mut integers = Context::from_chain(t.c.chain().clone());
            integers.without_vectors();
            let (x, y) = (t.c.encrypt(&t.s, &t.x), t.c.encrypt(&t.s, &t.y));
            for level in 1..=depth {
                let (x, y) = (t.c.at_level(&x, level).unwrap(), t.c.at_level(&y, level).unwrap());
                let plain = t.c.encode(&t.y, level);
                for step in 0..4 {
                    let number = Weight::Number(-0.75);
                    let terms = [(&x, number), (&y, Weight::Vector(&plain))];
                    let products = [(&x, &y), (&x, &x)];
                    let compute = |c: &Context| match step {
                        0 => c.sum_of_products(&t.keys, &products).unwrap(),
                        1 => c.weighted_sum(&terms, level).unwrap(),
                        2 => c.sum(&t.keys, &products, &terms, level).unwrap(),
                        _ => c.rotate(&t.keys, &x, 1).unwrap(),
                    };
                    let (a, b) = (compute(&t.c), compute(&integers));
                    assert!(*a.c0 == *b.c0 && *a.c1 == *b.c1, "depth {depth}, level {level}, step {step}");
                }
            }
        }
    }

    #[test]
    fn another_key_decrypts_nothing() {
        let t = setup(1, 40, (1, 50));
        let other = t.c.decrypt(&Secret::random(&t.c), &t.c.encrypt(&t.s, &t.x));
        assert!(other.iter().zip(&t.x).filter(|(a, b)| (*a - *b).abs() < 1.0).count() < 20);
    }
}
