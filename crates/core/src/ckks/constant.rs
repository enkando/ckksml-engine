//! The public vectors of a model.
//!
//! An encoded vector takes many times the memory of its values: one number for each coefficient and prime. A model has
//! thousands of them, and their encodings together can take more memory than everything else. So a [`Constant`] is its
//! values, and a program encodes it when an operation needs it, on the thread of the operation. The first ones of a
//! process stay encoded for the next programs, up to [`KEPT`] bytes.

use std::borrow::Cow;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::cipher::Plain;
use super::context::Context;

/// Bytes of encodings that stay in memory, for the whole process.
const KEPT: usize = 1 << 30;

/// Bytes of encodings in memory.
static USED: AtomicUsize = AtomicUsize::new(0);

/// A public vector for the operations of one level.
pub struct Constant {
    values: Vec<f64>,
    level: usize,
    encoded: OnceLock<Kept>,
}

/// An encoding, with its bytes of [`USED`].
struct Kept(Plain, usize);

impl Drop for Kept {
    fn drop(&mut self) {
        USED.fetch_sub(self.1, Ordering::Relaxed);
    }
}

/// Takes `bytes` of [`KEPT`], if there are as many left.
fn reserve(bytes: usize) -> bool {
    let fits = USED.fetch_add(bytes, Ordering::Relaxed) + bytes <= KEPT;
    if !fits {
        USED.fetch_sub(bytes, Ordering::Relaxed);
    }
    fits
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

    /// The vector for one operation: the encoding that stays in memory, or its coefficients.
    pub(super) fn for_operation(&self, c: &Context) -> Cow<'_, Plain> {
        if let Some(Kept(plain, _)) = self.encoded.get() {
            return Cow::Borrowed(plain);
        }
        let bytes = 8 * c.count(self.level) * c.size();
        if !reserve(bytes) {
            return Cow::Owned(c.encode_coefficients(&self.values, self.level));
        }
        let _ = self.encoded.set(Kept(self.encode(c), bytes)); // another thread may have been faster
        Cow::Borrowed(&self.encoded.get().expect("it was just set").0)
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
        let first = constant.for_operation(&c).rows().expect("there is memory for it").as_ptr();
        assert!(std::ptr::eq(first, constant.for_operation(&c).rows().expect("it stayed").as_ptr()));
        assert_eq!(constant.for_operation(&c).rows(), constant.encode(&c).rows());
        assert!(!reserve(KEPT + 1) && reserve(0));
    }
}
