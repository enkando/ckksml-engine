//! CKKS for whole programs: the operations that the instructions of the models are made of.

pub mod chain;
mod context;
mod convert;
mod embedding;

pub use chain::{Chain, Shape};
pub use context::Context;
