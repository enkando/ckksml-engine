//! Encrypted prediction engine for machine learning models.
//!
//! [`linear`] evaluates a whole linear model as one instruction. [`ckks`] has the operations that the programs of the
//! other models are made of. See `SPEC.md`.

#![cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))] // the vector instructions
pub mod ckks;
pub mod linear;
pub mod modulus;
pub mod ntt;
pub mod ring;
pub mod sample;
pub mod security;
mod simd;
pub mod wire;
