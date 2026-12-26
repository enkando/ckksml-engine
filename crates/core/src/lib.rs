//! Encrypted prediction engine for machine learning models.
//!
//! [`linear`] evaluates a whole linear model as one instruction. [`ckks`] has the operations that the programs of the
//! other models are made of. See `SPEC.md`.

pub mod ckks;
pub mod linear;
pub mod modulus;
pub mod ntt;
pub mod ring;
pub mod sample;
pub mod security;
mod simd;
pub mod wire;
