//! Encrypted prediction engine for machine learning models.
//!
//! The engine receives a whole model and plans its encrypted evaluation before anything is encrypted. See `SPEC.md`.

pub mod ckks;
pub mod linear;
pub mod modulus;
pub mod ntt;
pub mod ring;
pub mod sample;
pub mod security;
mod simd;
pub mod wire;
