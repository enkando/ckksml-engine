//! The public vectors of a model.
//!
//! An encoded vector takes many times the memory of its values: one number for each coefficient and prime. A model has
//! thousands of them, and their encodings together can take more memory than everything else. So a [`Constant`] is its
//! values, and a program encodes it when an operation needs it. The first ones of a process stay encoded for the next
//! programs, up to [`KEPT`] bytes. The others stay while operations of the program still need them, up to [`SHARED`]
//! bytes. What does not fit in either is transformed one row at a time, by each operation that reads it.

use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use rayon::prelude::*;

use super::cipher::Plain;
use super::context::Context;

/// A number of bytes that encodings may take.
pub(super) struct Budget {
    most: usize,
    used: AtomicUsize,
}

/// Encodings that stay in memory, for the whole process.
static KEPT: Budget = Budget { most: 1 << 30, used: AtomicUsize::new(0) };

/// Encodings that operations of running programs share.
static SHARED: Budget = Budget { most: 1 << 29, used: AtomicUsize::new(0) };

/// An encoding, with its bytes of a budget.
pub(super) struct Held(Plain, usize, &'static Budget);

impl Budget {
    /// The encoding that `encode` computes, if there is room for its `bytes`.
    fn hold(&'static self, bytes: usize, encode: impl FnOnce() -> Plain) -> Option<Held> {
        if self.used.fetch_add(bytes, Ordering::Relaxed) + bytes <= self.most {
            return Some(Held(encode(), bytes, self));
        }
        self.used.fetch_sub(bytes, Ordering::Relaxed);
        None
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.2.used.fetch_sub(self.1, Ordering::Relaxed);
    }
}

/// A public vector for the operations of one level.
pub struct Constant {
    values: Vec<f64>,
    level: usize,
    encoded: OnceLock<Held>,
}

impl Constant {
    /// A vector for the operations at `level`. Missing slots are zero.
    pub fn new(values: Vec<f64>, level: usize) -> Self {
        Self { values, level, encoded: OnceLock::new() }
    }

    /// The level of the operations that it is for.
    pub fn level(&self) -> usize {
        self.level
    }

    /// Bytes of the values.
    pub fn bytes(&self) -> usize {
        size_of_val(self.values.as_slice())
    }

    /// The transformed vector.
    pub fn encode(&self, c: &Context) -> Plain {
        c.encode(&self.values, self.level)
    }

    /// The transformed vector, computed on this thread only.
    fn encode_here(&self, c: &Context) -> Plain {
        c.encode_here(&self.values, self.level)
    }

    fn encoded_bytes(&self, c: &Context) -> usize {
        8 * c.count(self.level) * c.size()
    }
}

/// An encoding that an operation reads.
pub(super) enum Encoded<'a> {
    Kept(&'a Plain),
    Shared(Arc<Held>),
    /// The coefficients, for one operation.
    Own(Plain),
}

impl Deref for Encoded<'_> {
    type Target = Plain;

    fn deref(&self) -> &Plain {
        match self {
            Self::Kept(x) => x,
            Self::Shared(x) => &x.0,
            Self::Own(x) => x,
        }
    }
}

/// A constant of a program that runs.
struct Use<'a> {
    constant: &'a Constant,
    /// Operations that have not read it yet.
    readers: AtomicUsize,
    /// Whether a thread encodes it now.
    busy: AtomicBool,
    encoded: Mutex<Option<Arc<Held>>>,
}

impl<'a> Use<'a> {
    fn encoded(&self) -> MutexGuard<'_, Option<Arc<Held>>> {
        self.encoded.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The encoding, or `None` while another thread computes it. This thread does not start other work here, so a
    /// constant is never busy because of a thread that waits.
    fn get(&self, c: &Context) -> Option<Encoded<'a>> {
        let ready = || match self.constant.encoded.get() {
            Some(held) => Some(Encoded::Kept(&held.0)),
            None => self.encoded().clone().map(Encoded::Shared),
        };
        if let Some(encoded) = ready() {
            return Some(encoded);
        }
        if self.busy.swap(true, Ordering::Acquire) {
            return None;
        }
        // another thread may have finished it between the two checks
        let encoded = ready().unwrap_or_else(|| self.encode(c));
        self.busy.store(false, Ordering::Release);
        Some(encoded)
    }

    fn encode(&self, c: &Context) -> Encoded<'a> {
        let (constant, bytes) = (self.constant, self.constant.encoded_bytes(c));
        if let Some(held) = KEPT.hold(bytes, || constant.encode_here(c)) {
            return Encoded::Kept(&constant.encoded.get_or_init(|| held).0);
        }
        if self.readers.load(Ordering::Relaxed) > 1
            && let Some(held) = SHARED.hold(bytes, || constant.encode_here(c))
        {
            let held = Arc::new(held);
            *self.encoded() = Some(held.clone());
            return Encoded::Shared(held);
        }
        Encoded::Own(c.encode_coefficients(&constant.values, constant.level))
    }
}

/// The constants of a program that runs.
pub(super) struct Constants<'a>(Vec<Use<'a>>);

impl<'a> Constants<'a> {
    /// `readers` has the number of operations that read each constant.
    pub(super) fn new(constants: &[&'a Constant], readers: Vec<usize>) -> Self {
        let one = |(&constant, readers): (&&'a Constant, usize)| Use {
            constant,
            readers: AtomicUsize::new(readers),
            busy: AtomicBool::new(false),
            encoded: Mutex::new(None),
        };
        Self(constants.iter().zip(readers).map(one).collect())
    }

    /// The encodings that an operation needs. Operations that need the same ones divide the work.
    pub(super) fn get(&self, c: &Context, wanted: &[usize]) -> Vec<Encoded<'a>> {
        let mut found: Vec<_> = wanted.par_iter().map(|&p| self.0[p].get(c)).collect();
        for (found, &p) in found.iter_mut().zip(wanted) {
            while found.is_none() {
                std::thread::yield_now();
                *found = self.0[p].get(c);
            }
        }
        found.into_iter().flatten().collect()
    }

    /// An operation has read the constant.
    pub(super) fn read(&self, p: usize) {
        if self.0[p].readers.fetch_sub(1, Ordering::Relaxed) == 1 {
            drop(self.0[p].encoded().take());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Ciphertext, EvaluationKeys, Secret, Shape, Weight};
    use super::*;

    #[test]
    fn the_operations_give_the_same_bits_with_both_forms() {
        let shape = Shape { n: 1 << 11, depth: 3, scale_bits: 40, base_bits: 60, special: 2, special_bits: 50 };
        let mut c = Context::new(shape, None).expect("possible");
        let s = Secret::random(&c);
        let keys = EvaluationKeys::new(&c, &s, &[]);
        let vector = |k: i32| (0..1024).map(|i| f64::from((i * k) % 97) / 50.0 - 1.0).collect::<Vec<_>>();
        let x: Vec<Ciphertext> = (1..4).map(|k| c.encrypt(&s, &vector(k))).collect();
        for vectors in [true, false] {
            if !vectors {
                c.without_vectors();
            }
            for level in [3, 1] {
                let x: Vec<_> = x.iter().map(|x| c.at_level(x, level).unwrap()).collect();
                let results = [false, true].map(|coefficients| {
                    let encode = if coefficients { Context::encode_coefficients } else { Context::encode };
                    let w = [5, 7].map(|k| encode(&c, &vector(k), level));
                    let terms =
                        [(&x[0], Weight::Vector(&w[0])), (&x[1], Weight::Number(0.5)), (&x[2], Weight::Vector(&w[1]))];
                    [
                        c.weighted_sum(&terms, level),
                        c.sum(&keys, &[(&x[0], &x[1])], &terms, level),
                        c.add_plain(&x[0], &w[0]),
                        c.sub_plain(&x[1], &w[1]),
                    ]
                    .map(|x| x.unwrap().to_bytes())
                });
                assert!(results[0] == results[1], "level {level}, vectors {vectors}");
            }
        }
    }

    #[test]
    fn an_encoding_that_stays_is_the_one_of_the_vector() {
        let shape = Shape { n: 1 << 11, depth: 1, scale_bits: 40, base_bits: 60, special: 1, special_bits: 50 };
        let c = Context::new(shape, None).expect("possible");
        let constant = Constant::new(vec![0.25; 1024], 1);
        assert_eq!((constant.level(), constant.bytes()), (1, 8 * 1024));
        let uses = Constants::new(&[&constant], vec![2]);
        let first = uses.get(&c, &[0])[0].rows().expect("there is memory for it").as_ptr();
        assert!(std::ptr::eq(first, uses.get(&c, &[0, 0])[1].rows().expect("it stayed").as_ptr()));
        assert_eq!(uses.get(&c, &[0])[0].rows(), constant.encode(&c).rows());
    }

    #[test]
    fn a_budget_is_never_passed() {
        static SMALL: Budget = Budget { most: 100, used: AtomicUsize::new(0) };
        let shape = Shape { n: 1 << 11, depth: 1, scale_bits: 40, base_bits: 60, special: 1, special_bits: 50 };
        let c = Context::new(shape, None).expect("possible");
        let encode = || c.encode(&[1.0], 1);
        let first = SMALL.hold(60, encode);
        assert!(first.is_some() && SMALL.hold(41, encode).is_none() && SMALL.hold(40, encode).is_some());
        drop(first);
        assert!(SMALL.hold(100, encode).is_some());
        assert_eq!(SMALL.used.load(Ordering::Relaxed), 0);
    }
}
