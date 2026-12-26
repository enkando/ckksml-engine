//! Memory for polynomials, reused.
//!
//! A polynomial takes megabytes. The system hands out such blocks one page at a time, on their first use, and takes them
//! back when they are freed; that costs more than an addition of ciphertexts. So freed blocks are kept for the next
//! polynomials. Nothing secret is stored here: secrets are in vectors that are erased when dropped.

use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, PoisonError};

/// Bytes kept for each type of value.
const KEPT: usize = 256 << 20;

/// Blocks that are free.
pub(crate) struct Free<T> {
    blocks: Vec<Vec<T>>,
    bytes: usize,
}

/// Values that polynomials are made of.
pub(crate) trait Value: Copy + Default + 'static {
    fn free() -> &'static Mutex<Free<Self>>;
}

macro_rules! value {
    ($t:ty) => {
        impl Value for $t {
            fn free() -> &'static Mutex<Free<Self>> {
                static FREE: Mutex<Free<$t>> = Mutex::new(Free { blocks: Vec::new(), bytes: 0 });
                &FREE
            }
        }
    };
}

value!(u64);
value!(f64);

/// The rows of a polynomial.
pub(crate) struct Rows<T: Value = u64> {
    block: Vec<T>,
    len: usize,
}

impl<T: Value> Rows<T> {
    /// Rows to be written before they are read: their values are those of some earlier polynomial.
    pub(crate) fn unspecified(len: usize) -> Self {
        let mut free = T::free().lock().unwrap_or_else(PoisonError::into_inner);
        let fits = |block: &Vec<T>| (len..=2 * len).contains(&block.len());
        let block = free.blocks.iter().rposition(fits).map(|i| free.blocks.swap_remove(i));
        if let Some(block) = &block {
            free.bytes -= size_of_val(block.as_slice());
        }
        drop(free);
        Self { block: block.unwrap_or_else(|| vec![T::default(); len]), len }
    }

    /// Rows of zeros.
    pub(crate) fn zeros(len: usize) -> Self {
        let mut rows = Self::unspecified(len);
        rows.fill(T::default());
        rows
    }

    /// A copy.
    pub(crate) fn copied(values: &[T]) -> Self {
        let mut rows = Self::unspecified(values.len());
        rows.copy_from_slice(values);
        rows
    }

    /// Keeps the first `len` values.
    pub(crate) fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }
}

impl<T: Value> Drop for Rows<T> {
    fn drop(&mut self) {
        let bytes = size_of_val(self.block.as_slice());
        let mut free = T::free().lock().unwrap_or_else(PoisonError::into_inner);
        if free.bytes + bytes <= KEPT {
            free.bytes += bytes;
            free.blocks.push(std::mem::take(&mut self.block));
        }
    }
}

impl<T: Value> Clone for Rows<T> {
    fn clone(&self) -> Self {
        Self::copied(self)
    }
}

impl<T: Value> std::fmt::Debug for Rows<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Rows({} values)", self.len)
    }
}

impl<T: Value> Deref for Rows<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        &self.block[..self.len]
    }
}

impl<T: Value> DerefMut for Rows<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.block[..self.len]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_have_the_length_and_the_values_asked_for() {
        let len = 12_345; // no other test uses it
        let mut a = Rows::<u64>::zeros(len);
        assert!(a.len() == len && a.iter().all(|&x| x == 0));
        a.fill(7);
        a.truncate(10);
        assert_eq!(*a.clone(), [7; 10]);
        let address = a.as_ptr();
        drop(a);
        let b = Rows::<u64>::zeros(len - 1);
        assert!(b.as_ptr() == address && b.len() == len - 1 && b.iter().all(|&x| x == 0));
    }
}
