//! Keys that several parties hold together.

use std::sync::{Mutex, PoisonError};

use ckksml_engine::ckks;
use ckksml_engine::ckks::ShareError;
use ckksml_engine::sample::Seed;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyBytes;

use super::{Ciphertext, Context, EvaluationKeys, Rotation, run, slots};

fn refuse(error: ShareError) -> PyErr {
    match error {
        ShareError::OutOfOrder => PyRuntimeError::new_err(error.to_string()),
        _ => PyValueError::new_err(error.to_string()),
    }
}

/// One of the parties that hold a key together. Its secret stays in this object.
#[pyclass(module = "ckksml_engine.ckks", frozen)]
struct Party(Mutex<ckks::Party>, ckks::Shape);

impl Party {
    /// Runs with the party, for a context with its parameters.
    fn with<T: Send>(
        &self,
        py: Python,
        context: &Context,
        f: impl FnOnce(&mut ckks::Party, &ckks::Context) -> T + Send,
    ) -> PyResult<T> {
        context.check([self.1])?;
        Ok(run(py, || f(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner), &context.0)))
    }
}

#[pymethods]
impl Party {
    /// Draws the secret of a party. `session` is 32 random bytes that every party and the server know, and `steps` the
    /// rotations of the computation. Returns the party and its first message, for the server.
    #[staticmethod]
    fn new<'py>(
        py: Python<'py>,
        context: &Context,
        session: [u8; 32],
        steps: Vec<Rotation>,
    ) -> (Self, Bound<'py, PyBytes>) {
        let c = &context.0;
        let (party, message) = run(py, || ckks::Party::new(c, &Seed::from_bytes(session), &super::steps(c, &steps)));
        (Self(Mutex::new(party), c.chain().shape), PyBytes::new(py, &message))
    }

    /// Reads the answer of the server to the first messages. Returns the second message of the party.
    fn answer<'py>(&self, py: Python<'py>, context: &Context, answer: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
        let message = self.with(py, context, |party, c| party.answer(c, answer))?.map_err(refuse)?;
        Ok(PyBytes::new(py, &message))
    }

    /// Encrypts a vector under the joint key. Missing slots are zero.
    fn encrypt(&self, py: Python, context: &Context, x: PyReadonlyArray1<f64>) -> PyResult<Ciphertext> {
        let x = slots(&context.0, &x)?;
        let x = self.with(py, context, |party, c| party.encrypt(c, &x))?.map_err(refuse)?;
        Ok(context.ciphertext(x))
    }

    /// Decrypts every slot of a ciphertext that was moved to this party.
    fn decrypt<'py>(&self, py: Python<'py>, context: &Context, x: &Ciphertext) -> PyResult<Bound<'py, PyArray1<f64>>> {
        context.check([x.1])?;
        Ok(PyArray1::from_vec(py, self.with(py, context, |party, c| party.decrypt(c, &x.0))?))
    }

    /// The share of this party that moves a ciphertext to party number `target`, with errors of standard deviation
    /// `2**noise_bits`.
    fn share<'py>(
        &self,
        py: Python<'py>,
        context: &Context,
        x: &Ciphertext,
        target: usize,
        noise_bits: f64,
    ) -> PyResult<Bound<'py, PyBytes>> {
        context.check([x.1])?;
        let share = self.with(py, context, |party, c| party.share(c, &x.0, target, noise_bits))?.map_err(refuse)?;
        Ok(PyBytes::new(py, &share))
    }
}

/// What the server knows between the two rounds of the keys.
#[pyclass(module = "ckksml_engine.ckks", frozen)]
struct Coordinator(Mutex<Option<ckks::Coordinator>>, ckks::Shape);

#[pymethods]
impl Coordinator {
    /// Adds the first messages, one for each party in their order. Returns the coordinator and the answer for every
    /// party.
    #[staticmethod]
    fn new<'py>(
        py: Python<'py>,
        context: &Context,
        session: [u8; 32],
        steps: Vec<Rotation>,
        messages: Vec<PyBackedBytes>,
    ) -> PyResult<(Self, Bound<'py, PyBytes>)> {
        let (c, messages) = (&context.0, borrowed(&messages));
        let made =
            run(py, || ckks::Coordinator::new(c, &Seed::from_bytes(session), &super::steps(c, &steps), &messages));
        let (coordinator, answer) = made.map_err(refuse)?;
        Ok((Self(Mutex::new(Some(coordinator)), c.chain().shape), PyBytes::new(py, &answer)))
    }

    /// Adds the second messages. Returns the evaluation keys. It can be called once.
    fn finish(&self, py: Python, context: &Context, messages: Vec<PyBackedBytes>) -> PyResult<EvaluationKeys> {
        context.check([self.1])?;
        let coordinator = self.0.lock().unwrap_or_else(PoisonError::into_inner).take();
        let coordinator = coordinator.ok_or_else(|| refuse(ShareError::OutOfOrder))?;
        let messages = borrowed(&messages);
        let keys = run(py, || coordinator.finish(&context.0, &messages)).map_err(refuse)?;
        Ok(EvaluationKeys(keys, self.1))
    }
}

fn borrowed(messages: &[PyBackedBytes]) -> Vec<&[u8]> {
    messages.iter().map(|m| &m[..]).collect()
}

/// Moves a ciphertext to the party for which every party computed its share.
#[pyfunction]
fn combine_shares(py: Python, context: &Context, x: &Ciphertext, shares: Vec<PyBackedBytes>) -> PyResult<Ciphertext> {
    context.check([x.1])?;
    let shares = borrowed(&shares);
    let moved = run(py, || ckks::combine_shares(&context.0, &x.0, &shares)).map_err(refuse)?;
    Ok(context.ciphertext(moved))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(combine_shares, m)?)?;
    m.add_class::<Party>()?;
    m.add_class::<Coordinator>()
}
