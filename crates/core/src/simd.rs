//! Arithmetic modulo primes of at most 50 bits with floating-point vectors.
//!
//! A product of two residues does not fit in a double, but its rounded value and its rounding error do, and a fused
//! multiply-add gives both. The computations are generic over [`Lanes`], eight values processed together, and [`run`]
//! compiles them for AVX-512, for AVX2 and for NEON. Every value is an integer below `2^53` in absolute value, and the
//! operations take the same time whatever the values.
//!
//! This is the only module of the crate with `unsafe` code: the instructions themselves, in functions that [`run`]
//! calls only on processors that have them.
#![allow(unsafe_code)]

use std::sync::OnceLock;

/// Values processed together.
pub(crate) const LANES: usize = 8;

/// A computation that [`run`] compiles for each instruction set. `call` and every function that it calls must be
/// `#[inline(always)]`, and it must not use closures: what the compiler leaves out of the function compiled for the
/// instruction set is many times slower.
pub(crate) trait Kernel {
    /// The computation.
    fn call<L: Lanes>(self);
}

/// What a kernel does with the values that another one produces.
pub(crate) trait Sink<T> {
    /// Receives value number `i`. Must be `#[inline(always)]`.
    fn put(&mut self, i: usize, x: T);
}

/// Instruction sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)] // each processor has only some of them
pub(crate) enum Instructions {
    Avx512,
    Avx2,
    Neon,
}

/// The best instructions of the processor, if it has a fused multiply-add. `CKKSML_ENGINE_INSTRUCTIONS`, read once,
/// can ask for less: `none`, or `avx2` on a processor with AVX-512. The results are the same.
#[inline]
pub(crate) fn instructions() -> Option<Instructions> {
    #[cfg(test)]
    if let Some(forced) = tests::FORCED.get() {
        return Some(forced);
    }
    static CHOSEN: OnceLock<Option<Instructions>> = OnceLock::new();
    *CHOSEN.get_or_init(|| choose(std::env::var("CKKSML_ENGINE_INSTRUCTIONS").ok().as_deref()))
}

/// The best instructions of the processor within the `limit`.
fn choose(limit: Option<&str>) -> Option<Instructions> {
    if limit == Some("none") {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if limit != Some("avx2") && std::arch::is_x86_feature_detected!("avx512f") {
            return Some(Instructions::Avx512);
        }
        let avx2 = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
        avx2.then_some(Instructions::Avx2)
    }
    #[cfg(target_arch = "aarch64")]
    {
        Some(Instructions::Neon)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        None
    }
}

/// Runs the kernel. There must be [`instructions`] for it.
#[inline]
pub(crate) fn run(kernel: impl Kernel) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx512f")]
        fn avx512(kernel: impl Kernel) {
            kernel.call::<x86::Avx512>();
        }
        #[target_feature(enable = "avx2,fma")]
        fn avx2(kernel: impl Kernel) {
            kernel.call::<x86::Avx2>();
        }
        match instructions() {
            // SAFETY: the processor has the instructions.
            Some(Instructions::Avx512) => return unsafe { avx512(kernel) },
            Some(Instructions::Avx2) => return unsafe { avx2(kernel) },
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    if instructions().is_some() {
        return kernel.call::<arm::Neon>();
    }
    let _ = &kernel;
    unreachable!("no vector instructions");
}

/// Eight values.
pub(crate) trait Lanes: Copy {
    fn splat(x: f64) -> Self;
    fn load(x: &[f64; LANES]) -> Self;
    fn store(self, out: &mut [f64; LANES]);
    /// Residues, below `2^52`.
    fn from_residues(x: &[u64; LANES]) -> Self;
    /// Writes integers in `[0, 2^52)`.
    fn to_residues(self, out: &mut [u64; LANES]);
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    /// The rounded product.
    fn times(self, o: Self) -> Self;
    /// `self - a * b`, rounded once.
    fn minus_product(self, a: Self, b: Self) -> Self;
    fn round(self) -> Self;
    fn floor(self) -> Self;
    /// `self * a` rounded to an integer, for products of at most `2^51` in absolute value.
    #[inline(always)]
    fn integer_product(self, a: Self) -> Self {
        // the last bit of the sum counts units, so one rounding makes the integer
        let shift = Self::splat(6_755_399_441_055_744.0); // 1.5 * 2^52
        self.times_plus(a, shift).sub(shift)
    }
    /// `self * a + b`, rounded once.
    fn times_plus(self, a: Self, b: Self) -> Self;
    /// `self + q` where `self` is negative, else `self`.
    fn add_if_negative(self, q: Self) -> Self;
    /// Value `j` of vector `i` of the result is value `i` of vector `j`.
    fn transposed(x: [Self; LANES]) -> [Self; LANES];

    /// The value modulo `q` nearest to zero, or next to it.
    #[inline(always)]
    fn reduce(self, q: Prime<Self>) -> Self {
        self.minus_product(self.integer_product(q.inverse), q.q)
    }

    /// The value modulo `q` in `[0, q)`.
    #[inline(always)]
    fn canonical(self, q: Prime<Self>) -> Self {
        // the first result is in [-1, q], because of the rounding of the product
        let x = self.minus_product(self.times(q.inverse).floor(), q.q);
        x.add_if_negative(q.q).sub(q.q).add_if_negative(q.q)
    }

    /// `self * w` modulo `q`, with `quotient = w / q`. For `|self| <= m 2^50` and `|w| <= q / 2`, with `m <= 4`, the
    /// result is below `(1/2 + m/8) q` in absolute value.
    #[inline(always)]
    fn mul_factor(self, (w, quotient): (Self, Self), q: Prime<Self>) -> Self {
        let high = self.times(w);
        let excess = high.minus_product(self, w);
        high.minus_product(self.integer_product(quotient), q.q).sub(excess)
    }

    /// `self * o` modulo `q`. For `|self| <= m 2^50` and `0 <= o < q`, with `m <= 8`, the result is below
    /// `(1/2 + m/4) q` in absolute value.
    #[inline(always)]
    fn mul(self, o: Self, q: Prime<Self>) -> Self {
        let high = self.times(o);
        let excess = high.minus_product(self, o);
        high.minus_product(high.times(q.inverse).round(), q.q).sub(excess)
    }
}

/// A prime and its rounded inverse, as numbers or in every lane.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Prime<T = f64> {
    pub(crate) q: T,
    pub(crate) inverse: T,
}

impl Prime {
    pub(crate) fn new(q: u64) -> Self {
        Self { q: q as f64, inverse: 1.0 / q as f64 }
    }

    #[inline(always)]
    pub(crate) fn splat<L: Lanes>(self) -> Prime<L> {
        Prime { q: L::splat(self.q), inverse: L::splat(self.inverse) }
    }

    /// The representative of `w` nearest to zero, for `w` in `[0, q)`.
    #[inline(always)]
    pub(crate) fn centered(self, w: u64) -> f64 {
        let w = w as f64;
        if 2.0 * w > self.q { w - self.q } else { w }
    }

    /// `w` as a factor, and its quotient by the prime.
    #[inline(always)]
    pub(crate) fn factor<L: Lanes>(self, w: u64) -> (L, L) {
        let w = self.centered(w);
        (L::splat(w), L::splat(w / self.q))
    }
}

/// Factors for [`Lanes::mul_factor`], and their quotients by the prime.
#[derive(Clone, Debug, Default)]
pub(crate) struct Factors {
    w: Vec<f64>,
    quotient: Vec<f64>,
}

impl Factors {
    pub(crate) fn new(w: impl Iterator<Item = u64>, q: Prime) -> Self {
        let w: Vec<f64> = w.map(|w| q.centered(w)).collect();
        Self { quotient: w.iter().map(|w| w / q.q).collect(), w }
    }

    /// Factor number `i`, in every lane.
    #[inline(always)]
    pub(crate) fn one<L: Lanes>(&self, i: usize) -> (L, L) {
        (L::splat(self.w[i]), L::splat(self.quotient[i]))
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{LANES, Lanes};

    /// `2^52`: added to an integer below it, the sum has the integer in its lowest bits.
    const SHIFT: f64 = 4_503_599_627_370_496.0;

    // SAFETY, for every function of both types: values of these types exist only inside the functions that `run`
    // compiles for the instruction set, and memory is read and written through references to arrays of the right size.

    #[derive(Clone, Copy)]
    pub(crate) struct Avx512(__m512d);

    impl Lanes for Avx512 {
        #[inline(always)]
        fn splat(x: f64) -> Self {
            Self(unsafe { _mm512_set1_pd(x) })
        }

        #[inline(always)]
        fn load(x: &[f64; LANES]) -> Self {
            Self(unsafe { _mm512_loadu_pd(x.as_ptr()) })
        }

        #[inline(always)]
        fn store(self, out: &mut [f64; LANES]) {
            unsafe { _mm512_storeu_pd(out.as_mut_ptr(), self.0) }
        }

        #[inline(always)]
        fn from_residues(x: &[u64; LANES]) -> Self {
            unsafe {
                let shift = _mm512_set1_pd(SHIFT);
                let bits = _mm512_or_si512(_mm512_loadu_si512(x.as_ptr().cast()), _mm512_castpd_si512(shift));
                Self(_mm512_sub_pd(_mm512_castsi512_pd(bits), shift))
            }
        }

        #[inline(always)]
        fn to_residues(self, out: &mut [u64; LANES]) {
            unsafe {
                let shift = _mm512_set1_pd(SHIFT);
                let bits = _mm512_castpd_si512(_mm512_add_pd(self.0, shift));
                _mm512_storeu_si512(out.as_mut_ptr().cast(), _mm512_xor_si512(bits, _mm512_castpd_si512(shift)));
            }
        }

        #[inline(always)]
        fn add(self, o: Self) -> Self {
            Self(unsafe { _mm512_add_pd(self.0, o.0) })
        }

        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            Self(unsafe { _mm512_sub_pd(self.0, o.0) })
        }

        #[inline(always)]
        fn times(self, o: Self) -> Self {
            Self(unsafe { _mm512_mul_pd(self.0, o.0) })
        }

        #[inline(always)]
        fn minus_product(self, a: Self, b: Self) -> Self {
            Self(unsafe { _mm512_fnmadd_pd(a.0, b.0, self.0) })
        }

        #[inline(always)]
        fn times_plus(self, a: Self, b: Self) -> Self {
            Self(unsafe { _mm512_fmadd_pd(self.0, a.0, b.0) })
        }

        #[inline(always)]
        fn round(self) -> Self {
            Self(unsafe { _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(self.0) })
        }

        #[inline(always)]
        fn floor(self) -> Self {
            Self(unsafe { _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(self.0) })
        }

        #[inline(always)]
        fn add_if_negative(self, q: Self) -> Self {
            unsafe {
                let negative = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(self.0, _mm512_setzero_pd());
                Self(_mm512_mask_add_pd(self.0, negative, self.0, q.0))
            }
        }

        #[inline(always)]
        fn transposed(x: [Self; LANES]) -> [Self; LANES] {
            unsafe {
                let [a, b, c, d, e, f, g, h] = x.map(|x| x.0);
                let (ab0, ab1) = (_mm512_unpacklo_pd(a, b), _mm512_unpackhi_pd(a, b));
                let (cd0, cd1) = (_mm512_unpacklo_pd(c, d), _mm512_unpackhi_pd(c, d));
                let (ef0, ef1) = (_mm512_unpacklo_pd(e, f), _mm512_unpackhi_pd(e, f));
                let (gh0, gh1) = (_mm512_unpacklo_pd(g, h), _mm512_unpackhi_pd(g, h));
                // pairs of values: 0x88 takes pairs 0 and 2 of each operand, 0xdd takes pairs 1 and 3
                let (p0, p2) = (_mm512_shuffle_f64x2::<0x88>(ab0, cd0), _mm512_shuffle_f64x2::<0xdd>(ab0, cd0));
                let (p1, p3) = (_mm512_shuffle_f64x2::<0x88>(ab1, cd1), _mm512_shuffle_f64x2::<0xdd>(ab1, cd1));
                let (r0, r2) = (_mm512_shuffle_f64x2::<0x88>(ef0, gh0), _mm512_shuffle_f64x2::<0xdd>(ef0, gh0));
                let (r1, r3) = (_mm512_shuffle_f64x2::<0x88>(ef1, gh1), _mm512_shuffle_f64x2::<0xdd>(ef1, gh1));
                [
                    Self(_mm512_shuffle_f64x2::<0x88>(p0, r0)),
                    Self(_mm512_shuffle_f64x2::<0x88>(p1, r1)),
                    Self(_mm512_shuffle_f64x2::<0x88>(p2, r2)),
                    Self(_mm512_shuffle_f64x2::<0x88>(p3, r3)),
                    Self(_mm512_shuffle_f64x2::<0xdd>(p0, r0)),
                    Self(_mm512_shuffle_f64x2::<0xdd>(p1, r1)),
                    Self(_mm512_shuffle_f64x2::<0xdd>(p2, r2)),
                    Self(_mm512_shuffle_f64x2::<0xdd>(p3, r3)),
                ]
            }
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) struct Avx2(__m256d, __m256d);

    /// Applies an instruction to both halves.
    macro_rules! halves {
        ($f:expr; $($x:expr),+) => {
            Self(unsafe { $f($($x.0),+) }, unsafe { $f($($x.1),+) })
        };
    }

    #[inline(always)]
    unsafe fn transposed4(a: __m256d, b: __m256d, c: __m256d, d: __m256d) -> [__m256d; 4] {
        unsafe {
            let (ab0, ab1) = (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b));
            let (cd0, cd1) = (_mm256_unpacklo_pd(c, d), _mm256_unpackhi_pd(c, d));
            [
                _mm256_permute2f128_pd::<0x20>(ab0, cd0),
                _mm256_permute2f128_pd::<0x20>(ab1, cd1),
                _mm256_permute2f128_pd::<0x31>(ab0, cd0),
                _mm256_permute2f128_pd::<0x31>(ab1, cd1),
            ]
        }
    }

    impl Lanes for Avx2 {
        #[inline(always)]
        fn splat(x: f64) -> Self {
            let half = unsafe { _mm256_set1_pd(x) };
            Self(half, half)
        }

        #[inline(always)]
        fn load(x: &[f64; LANES]) -> Self {
            unsafe { Self(_mm256_loadu_pd(x.as_ptr()), _mm256_loadu_pd(x.as_ptr().add(4))) }
        }

        #[inline(always)]
        fn store(self, out: &mut [f64; LANES]) {
            unsafe {
                _mm256_storeu_pd(out.as_mut_ptr(), self.0);
                _mm256_storeu_pd(out.as_mut_ptr().add(4), self.1);
            }
        }

        #[inline(always)]
        fn from_residues(x: &[u64; LANES]) -> Self {
            unsafe {
                let shift = _mm256_set1_pd(SHIFT);
                let low = _mm256_or_pd(_mm256_loadu_pd(x.as_ptr().cast()), shift);
                let high = _mm256_or_pd(_mm256_loadu_pd(x.as_ptr().add(4).cast()), shift);
                Self(_mm256_sub_pd(low, shift), _mm256_sub_pd(high, shift))
            }
        }

        #[inline(always)]
        fn to_residues(self, out: &mut [u64; LANES]) {
            unsafe {
                let shift = _mm256_set1_pd(SHIFT);
                let (low, high) = (_mm256_add_pd(self.0, shift), _mm256_add_pd(self.1, shift));
                _mm256_storeu_pd(out.as_mut_ptr().cast(), _mm256_xor_pd(low, shift));
                _mm256_storeu_pd(out.as_mut_ptr().add(4).cast(), _mm256_xor_pd(high, shift));
            }
        }

        #[inline(always)]
        fn add(self, o: Self) -> Self {
            halves!(_mm256_add_pd; self, o)
        }

        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            halves!(_mm256_sub_pd; self, o)
        }

        #[inline(always)]
        fn times(self, o: Self) -> Self {
            halves!(_mm256_mul_pd; self, o)
        }

        #[inline(always)]
        fn minus_product(self, a: Self, b: Self) -> Self {
            halves!(_mm256_fnmadd_pd; a, b, self)
        }

        #[inline(always)]
        fn times_plus(self, a: Self, b: Self) -> Self {
            halves!(_mm256_fmadd_pd; self, a, b)
        }

        #[inline(always)]
        fn round(self) -> Self {
            halves!(_mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>; self)
        }

        #[inline(always)]
        fn floor(self) -> Self {
            halves!(_mm256_round_pd::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>; self)
        }

        #[inline(always)]
        fn add_if_negative(self, q: Self) -> Self {
            unsafe {
                let zero = _mm256_setzero_pd();
                let low = _mm256_and_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(self.0, zero), q.0);
                let high = _mm256_and_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(self.1, zero), q.1);
                self.add(Self(low, high))
            }
        }

        #[inline(always)]
        fn transposed(x: [Self; LANES]) -> [Self; LANES] {
            unsafe {
                let a = transposed4(x[0].0, x[1].0, x[2].0, x[3].0);
                let b = transposed4(x[4].0, x[5].0, x[6].0, x[7].0);
                let c = transposed4(x[0].1, x[1].1, x[2].1, x[3].1);
                let d = transposed4(x[4].1, x[5].1, x[6].1, x[7].1);
                [
                    Self(a[0], b[0]),
                    Self(a[1], b[1]),
                    Self(a[2], b[2]),
                    Self(a[3], b[3]),
                    Self(c[0], d[0]),
                    Self(c[1], d[1]),
                    Self(c[2], d[2]),
                    Self(c[3], d[3]),
                ]
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    use super::{LANES, Lanes};

    // SAFETY, for every function: every 64-bit ARM processor has these instructions, and memory is read and written
    // through references to arrays of the right size.

    #[derive(Clone, Copy)]
    pub(crate) struct Neon(float64x2_t, float64x2_t, float64x2_t, float64x2_t);

    /// Applies an instruction to each quarter.
    macro_rules! quarters {
        ($f:expr; $($x:expr),+) => {
            unsafe { Neon($f($($x.0),+), $f($($x.1),+), $f($($x.2),+), $f($($x.3),+)) }
        };
    }

    impl Lanes for Neon {
        #[inline(always)]
        fn integer_product(self, a: Self) -> Self {
            // the multiply-add would overwrite its constant, which costs a copy
            self.times(a).round()
        }

        #[inline(always)]
        fn splat(x: f64) -> Self {
            let quarter = unsafe { vdupq_n_f64(x) };
            Self(quarter, quarter, quarter, quarter)
        }

        #[inline(always)]
        fn load(x: &[f64; LANES]) -> Self {
            let x = x.as_ptr();
            unsafe { Self(vld1q_f64(x), vld1q_f64(x.add(2)), vld1q_f64(x.add(4)), vld1q_f64(x.add(6))) }
        }

        #[inline(always)]
        fn store(self, out: &mut [f64; LANES]) {
            let out = out.as_mut_ptr();
            unsafe {
                vst1q_f64(out, self.0);
                vst1q_f64(out.add(2), self.1);
                vst1q_f64(out.add(4), self.2);
                vst1q_f64(out.add(6), self.3);
            }
        }

        #[inline(always)]
        fn from_residues(x: &[u64; LANES]) -> Self {
            #[inline(always)]
            unsafe fn quarter(x: &[u64; 2]) -> float64x2_t {
                unsafe { vcvtq_f64_u64(vld1q_u64(x.as_ptr())) }
            }
            let x = x.as_chunks().0;
            unsafe { Self(quarter(&x[0]), quarter(&x[1]), quarter(&x[2]), quarter(&x[3])) }
        }

        #[inline(always)]
        fn to_residues(self, out: &mut [u64; LANES]) {
            let out = out.as_mut_ptr();
            unsafe {
                vst1q_u64(out, vcvtq_u64_f64(self.0));
                vst1q_u64(out.add(2), vcvtq_u64_f64(self.1));
                vst1q_u64(out.add(4), vcvtq_u64_f64(self.2));
                vst1q_u64(out.add(6), vcvtq_u64_f64(self.3));
            }
        }

        #[inline(always)]
        fn add(self, o: Self) -> Self {
            quarters!(vaddq_f64; self, o)
        }

        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            quarters!(vsubq_f64; self, o)
        }

        #[inline(always)]
        fn times(self, o: Self) -> Self {
            quarters!(vmulq_f64; self, o)
        }

        #[inline(always)]
        fn minus_product(self, a: Self, b: Self) -> Self {
            quarters!(vfmsq_f64; self, a, b)
        }

        #[inline(always)]
        fn times_plus(self, a: Self, b: Self) -> Self {
            quarters!(vfmaq_f64; b, self, a)
        }

        #[inline(always)]
        fn round(self) -> Self {
            quarters!(vrndnq_f64; self)
        }

        #[inline(always)]
        fn floor(self) -> Self {
            quarters!(vrndmq_f64; self)
        }

        #[inline(always)]
        fn add_if_negative(self, q: Self) -> Self {
            #[inline(always)]
            unsafe fn quarter(x: float64x2_t, q: float64x2_t) -> float64x2_t {
                unsafe {
                    let added = vandq_u64(vcltzq_f64(x), vreinterpretq_u64_f64(q));
                    vaddq_f64(x, vreinterpretq_f64_u64(added))
                }
            }
            quarters!(quarter; self, q)
        }

        #[inline(always)]
        fn transposed(x: [Self; LANES]) -> [Self; LANES] {
            /// Vectors `2 i` and `2 i + 1` of the result, from the quarters number `i`.
            macro_rules! two {
                ($quarter:tt) => {
                    unsafe {
                        [
                            Self(
                                vzip1q_f64(x[0].$quarter, x[1].$quarter),
                                vzip1q_f64(x[2].$quarter, x[3].$quarter),
                                vzip1q_f64(x[4].$quarter, x[5].$quarter),
                                vzip1q_f64(x[6].$quarter, x[7].$quarter),
                            ),
                            Self(
                                vzip2q_f64(x[0].$quarter, x[1].$quarter),
                                vzip2q_f64(x[2].$quarter, x[3].$quarter),
                                vzip2q_f64(x[4].$quarter, x[5].$quarter),
                                vzip2q_f64(x[6].$quarter, x[7].$quarter),
                            ),
                        ]
                    }
                };
            }
            let ([a, b], [c, d], [e, f], [g, h]) = (two!(0), two!(1), two!(2), two!(3));
            [a, b, c, d, e, f, g, h]
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;

    use super::*;
    use crate::modulus::{Modulus, primes};

    thread_local! {
        /// Replaces the best instructions in the tests of one thread.
        pub(crate) static FORCED: Cell<Option<Instructions>> = const { Cell::new(None) };
    }

    /// Calls `f` with each instruction set of the processor.
    pub(crate) fn with_each_instruction_set(f: impl Fn()) {
        let sets: &[Instructions] = match instructions() {
            Some(Instructions::Avx512) => &[Instructions::Avx512, Instructions::Avx2],
            Some(Instructions::Avx2) => &[Instructions::Avx2],
            Some(Instructions::Neon) => &[Instructions::Neon],
            None => &[],
        };
        for &set in sets {
            FORCED.set(Some(set));
            f();
        }
        FORCED.set(None);
    }

    #[test]
    fn a_limit_never_gives_more_than_it_says() {
        assert_eq!(choose(Some("none")), None);
        assert_ne!(choose(Some("avx2")), Some(Instructions::Avx512));
        assert_eq!(choose(Some("anything else")), choose(None));
    }

    struct Products<'a>(&'a mut [u64], &'a [u64], u64);

    impl Kernel for Products<'_> {
        #[inline(always)]
        fn call<L: Lanes>(self) {
            let prime = Prime::new(self.2);
            let q = prime.splat::<L>();
            for (x, y) in self.0.as_chunks_mut().0.iter_mut().zip(self.1.as_chunks().0) {
                let (a, b) = (L::from_residues(x), L::from_residues(y));
                let large = a.sub(L::splat(8.0 * prime.q)); // as large as an operand can be
                let product = large.mul(b, q);
                let mut values = [0.0; LANES];
                product.store(&mut values);
                assert!(values.iter().all(|r| r.abs() <= 2.5 * prime.q));
                product.canonical(q).to_residues(x);
            }
        }
    }

    #[test]
    fn products_match_the_integers() {
        with_each_instruction_set(|| {
            for bits in [20, 35, 49, 50] {
                let q = primes(bits, 1 << 10, 1)[0];
                let m = Modulus::new(q);
                let mut values = vec![0, 1, q - 1, q - 2, q / 2, q / 2 + 1, q / 3, 2];
                values.extend((0..1016_u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) % q));
                for turn in [0, 1, 5] {
                    let mut other = values.clone();
                    other.rotate_left(turn);
                    let expected: Vec<u64> = values.iter().zip(&other).map(|(&a, &b)| m.mul(a, b)).collect();
                    let mut got = values.clone();
                    run(Products(&mut got, &other, q));
                    assert_eq!(got, expected, "q = {q}");
                }
            }
        });
    }

    struct Transposed<'a>(&'a mut [[f64; LANES]; LANES]);

    impl Kernel for Transposed<'_> {
        #[inline(always)]
        fn call<L: Lanes>(self) {
            let x = L::transposed(std::array::from_fn(|i| L::load(&self.0[i])));
            for (x, out) in x.into_iter().zip(self.0) {
                x.store(out);
            }
        }
    }

    #[test]
    fn transposed_swaps_rows_and_columns() {
        with_each_instruction_set(|| {
            let mut x = std::array::from_fn(|i| std::array::from_fn(|j| (8 * i + j) as f64));
            run(Transposed(&mut x));
            assert_eq!(x, std::array::from_fn(|i| std::array::from_fn(|j| (8 * j + i) as f64)));
        });
    }
}
