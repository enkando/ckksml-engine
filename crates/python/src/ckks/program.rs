//! Computations that Python records and the engine runs together.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, mpsc};
use std::time::Duration;

use ckksml_engine::ckks;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::{Ciphertext, Context, EvaluationKeys, Plaintext, refuse, run};

/// How often a long run asks Python whether the user interrupted it.
const PATIENCE: Duration = Duration::from_millis(100);

/// A value of a program, not computed yet.
#[pyclass(module = "ckksml_engine.ckks", frozen)]
pub struct Value {
    program: u64,
    index: usize,
    level: usize,
}

#[pymethods]
impl Value {
    /// Products that can still follow one another.
    #[getter]
    fn level(&self) -> usize {
        self.level
    }
}

/// What an operation takes: a value of the program or a ciphertext.
#[derive(FromPyObject)]
enum Operand {
    Value(Py<Value>),
    Ciphertext(Py<Ciphertext>),
}

/// A weight of a sum: a number or an encoded vector.
#[derive(FromPyObject)]
enum Weight {
    Vector(Py<Plaintext>),
    Number(f64),
}

#[derive(Default)]
struct Recorded {
    program: ckks::Program,
    ciphertexts: Vec<Py<Ciphertext>>,
    plains: Vec<Py<Plaintext>>,
    /// The numbers of the ciphertexts and of the vectors that are already in the program, by address. The program keeps
    /// the objects, so an address stays theirs.
    known: HashMap<usize, usize>,
}

/// Operations recorded one by one and computed together by `run`, where those that do not depend on one another share
/// the threads. The results have the same bits as those of the methods of `Context`.
#[pyclass(module = "ckksml_engine.ckks", frozen)]
pub struct Program {
    context: Py<Context>,
    number: u64,
    recorded: Mutex<Recorded>,
}

impl Program {
    fn recorded(&self) -> MutexGuard<'_, Recorded> {
        self.recorded.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn operand(&self, r: &mut Recorded, x: &Operand, py: Python) -> PyResult<usize> {
        match x {
            Operand::Value(v) if v.get().program == self.number => Ok(v.get().index),
            Operand::Value(_) => Err(PyValueError::new_err("a value belongs to another program")),
            Operand::Ciphertext(x) => {
                let address = x.as_ptr() as usize;
                if let Some(&index) = r.known.get(&address) {
                    return Ok(index);
                }
                self.context.get().check([x.get().1])?;
                let index = r.program.input(x.get().0.level());
                r.ciphertexts.push(x.clone_ref(py));
                r.known.insert(address, index);
                Ok(index)
            }
        }
    }

    fn plain(&self, r: &mut Recorded, x: &Py<Plaintext>, py: Python) -> PyResult<usize> {
        let address = x.as_ptr() as usize;
        if let Some(&index) = r.known.get(&address) {
            return Ok(index);
        }
        self.context.get().check([x.get().1])?;
        let index = r.program.plain(x.get().0.level());
        r.plains.push(x.clone_ref(py));
        r.known.insert(address, index);
        Ok(index)
    }

    fn value(&self, r: &Recorded, index: usize) -> Value {
        Value { program: self.number, index, level: r.program.level(index) }
    }
}

#[pymethods]
impl Program {
    #[new]
    fn new(context: Py<Context>) -> Self {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        Self { context, number: COUNT.fetch_add(1, Ordering::Relaxed), recorded: Mutex::default() }
    }

    fn __len__(&self) -> usize {
        self.recorded().program.len()
    }

    fn add(&self, py: Python, x: Operand, y: Operand) -> PyResult<Value> {
        let r = &mut *self.recorded();
        let (x, y) = (self.operand(r, &x, py)?, self.operand(r, &y, py)?);
        let index = r.program.add(x, y);
        Ok(self.value(r, index))
    }

    fn sub(&self, py: Python, x: Operand, y: Operand) -> PyResult<Value> {
        let r = &mut *self.recorded();
        let (x, y) = (self.operand(r, &x, py)?, self.operand(r, &y, py)?);
        let index = r.program.sub(x, y);
        Ok(self.value(r, index))
    }

    fn neg(&self, py: Python, x: Operand) -> PyResult<Value> {
        let r = &mut *self.recorded();
        let x = self.operand(r, &x, py)?;
        let index = r.program.neg(x);
        Ok(self.value(r, index))
    }

    fn add_number(&self, py: Python, x: Operand, y: f64) -> PyResult<Value> {
        let r = &mut *self.recorded();
        let x = self.operand(r, &x, py)?;
        let index = r.program.add_number(x, y);
        Ok(self.value(r, index))
    }

    /// `x + y`, with `y` encoded at the level of `x`.
    fn add_plain(&self, py: Python, x: Operand, y: Py<Plaintext>) -> PyResult<Value> {
        let r = &mut *self.recorded();
        let (x, y) = (self.operand(r, &x, py)?, self.plain(r, &y, py)?);
        let index = r.program.add_plain(x, y).map_err(refuse)?;
        Ok(self.value(r, index))
    }

    /// `x - y`, with `y` encoded at the level of `x`.
    fn sub_plain(&self, py: Python, x: Operand, y: Py<Plaintext>) -> PyResult<Value> {
        let r = &mut *self.recorded();
        let (x, y) = (self.operand(r, &x, py)?, self.plain(r, &y, py)?);
        let index = r.program.sub_plain(x, y).map_err(refuse)?;
        Ok(self.value(r, index))
    }

    /// The sum of `x * y` over the pairs and of `weight * x` over the terms, with one relinearization and one rescaling:
    /// computed at `level`, the result is one level lower. The values may come from any level from there up. Vectors are
    /// encoded at `level`.
    fn sum(
        &self,
        py: Python,
        pairs: Vec<(Operand, Operand)>,
        terms: Vec<Operand>,
        weights: Vec<Weight>,
        level: usize,
    ) -> PyResult<Value> {
        if terms.len() != weights.len() || pairs.is_empty() && terms.is_empty() {
            return Err(PyValueError::new_err("a sum needs something to add, and one weight for each term"));
        }
        let r = &mut *self.recorded();
        let mut products = Vec::with_capacity(pairs.len());
        for (x, y) in &pairs {
            products.push((self.operand(r, x, py)?, self.operand(r, y, py)?));
        }
        let mut weighted = Vec::with_capacity(terms.len());
        for (x, w) in terms.iter().zip(&weights) {
            let w = match w {
                Weight::Number(w) => ckks::Factor::Number(*w),
                Weight::Vector(p) => ckks::Factor::Vector(self.plain(r, p, py)?),
            };
            weighted.push((self.operand(r, x, py)?, w));
        }
        let index = r.program.sum(products, weighted, level).map_err(refuse)?;
        Ok(self.value(r, index))
    }

    /// Rotates the slots to the left.
    fn rotate(&self, py: Python, x: Operand, k: usize) -> PyResult<Value> {
        let r = &mut *self.recorded();
        let x = self.operand(r, &x, py)?;
        let index = r.program.rotate(x, k);
        Ok(self.value(r, index))
    }

    /// The ciphertexts of `outputs`. Only what they need is computed.
    fn run(&self, py: Python, keys: &EvaluationKeys, outputs: Vec<Operand>) -> PyResult<Vec<Ciphertext>> {
        let context = self.context.get();
        context.check([keys.1])?;
        let (program, ciphertexts, plains, outputs) = {
            let r = &mut *self.recorded();
            let outputs: Vec<_> = outputs.iter().map(|x| self.operand(r, x, py)).collect::<PyResult<_>>()?;
            let ciphertexts: Vec<_> = r.ciphertexts.iter().map(|x| x.clone_ref(py)).collect();
            let plains: Vec<_> = r.plains.iter().map(|x| x.clone_ref(py)).collect();
            (r.program.clone(), ciphertexts, plains, outputs)
        };
        let inputs: Vec<_> = ciphertexts.iter().map(|x| &x.get().0).collect();
        let plains: Vec<_> = plains.iter().map(|x| &x.get().0).collect();
        let stop = AtomicBool::new(false);
        let compute = || context.0.run(&program, &keys.0, &inputs, &plains, &outputs, &stop);
        // another thread computes, and this one listens to the user
        let result = std::thread::scope(|scope| {
            let (done, wait) = mpsc::channel();
            let wait = Mutex::new(wait); // so that it can be used without the Python lock
            let wait = || wait.lock().unwrap_or_else(PoisonError::into_inner).recv_timeout(PATIENCE);
            let worker = scope.spawn(move || {
                let result = Python::attach(|py| run(py, compute));
                let _ = done.send(());
                result
            });
            let mut interrupted = Ok(());
            while py.detach(wait) == Err(mpsc::RecvTimeoutError::Timeout) {
                if interrupted.is_ok() {
                    interrupted = py.check_signals();
                    stop.store(interrupted.is_err(), Ordering::Relaxed);
                }
            }
            let result = py.detach(|| worker.join()).unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            interrupted.map(|()| result)
        })?;
        Ok(result.map_err(refuse)?.into_iter().map(|x| context.ciphertext(x)).collect())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Program>()?;
    m.add_class::<Value>()
}
