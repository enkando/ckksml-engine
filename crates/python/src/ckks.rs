//! The operations on ciphertexts that ckksml runs its model programs with.

use std::sync::{Arc, RwLock};

use ckksml_engine::ckks;
use ckksml_engine::security::Security;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Threads of the operations. `None` is one thread for each processor.
static POOL: RwLock<Option<Arc<rayon::ThreadPool>>> = RwLock::new(None);

/// Sets the number of threads of the operations (0: one for each processor).
#[pyfunction]
fn set_threads(count: usize) -> PyResult<()> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(count).build();
    let pool = pool.map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    *POOL.write().expect("no thread panics while it holds the pool") = Some(Arc::new(pool));
    Ok(())
}

/// The number of threads of the operations.
#[pyfunction]
fn threads() -> usize {
    let pool = POOL.read().expect("no thread panics while it holds the pool");
    pool.as_ref().map_or_else(rayon::current_num_threads, |p| p.current_num_threads())
}

/// Runs without the Python lock, on the chosen threads.
fn run<T: Send>(py: Python, f: impl FnOnce() -> T + Send) -> T {
    py.detach(|| {
        let pool = POOL.read().expect("no thread panics while it holds the pool").clone();
        match pool {
            Some(pool) => pool.install(f),
            None => f(),
        }
    })
}

fn security_level(bits: Option<u32>) -> PyResult<Option<Security>> {
    match bits {
        None => Ok(None),
        Some(128) => Ok(Some(Security::Bits128)),
        Some(192) => Ok(Some(Security::Bits192)),
        Some(256) => Ok(Some(Security::Bits256)),
        Some(_) => Err(PyValueError::new_err("security must be 128, 192, 256 or None")),
    }
}

fn malformed(what: &str) -> PyErr {
    PyValueError::new_err(format!("these bytes are not {what} for these parameters"))
}

fn refuse(error: ckks::Error) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

/// The parameters with the cheapest products among `rings`, as `(n, special, special_bits)`, or `None` when no ring is secure.
///
/// `security=None` skips the check of the security, for tests only.
#[pyfunction]
#[pyo3(signature = (rings, depth, scale_bits, base_bits, security))]
fn choose(
    py: Python,
    rings: Vec<usize>,
    depth: usize,
    scale_bits: u32,
    base_bits: u32,
    security: Option<u32>,
) -> PyResult<Option<(usize, usize, u32)>> {
    let security = security_level(security)?;
    let chain = py.detach(|| ckks::Chain::choose(&rings, depth, scale_bits, base_bits, security));
    Ok(chain.map(|c| (c.shape.n, c.shape.special, c.shape.special_bits)))
}

/// Primes, scales and tables of a computation. Holds no key.
#[pyclass(module = "ckksml_engine.ckks", frozen)]
struct Context(ckks::Context);

/// Secret key.
#[pyclass(module = "ckksml_engine.ckks", frozen)]
struct SecretKey(ckks::Secret);

/// Keys with which a server multiplies and rotates.
#[pyclass(module = "ckksml_engine.ckks", frozen)]
struct EvaluationKeys(ckks::EvaluationKeys);

/// Encrypted vector.
#[pyclass(module = "ckksml_engine.ckks", frozen)]
struct Ciphertext(ckks::Ciphertext);

/// Encoded public vector.
#[pyclass(module = "ckksml_engine.ckks", frozen)]
struct Plaintext(ckks::Plain);

#[pymethods]
impl Ciphertext {
    /// Products that can still follow one another.
    #[getter]
    fn level(&self) -> usize {
        self.0.level()
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &py.detach(|| self.0.to_bytes()))
    }
}

#[pymethods]
impl Plaintext {
    /// Bytes of memory.
    #[getter]
    fn nbytes(&self) -> usize {
        self.0.bytes()
    }
}

#[pymethods]
impl SecretKey {
    /// The bytes to store. Anyone who reads them can decrypt.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.to_bytes())
    }
}

#[pymethods]
impl EvaluationKeys {
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &py.detach(|| self.0.to_bytes()))
    }

    /// The rotations that the keys allow.
    fn steps(&self) -> Vec<usize> {
        self.0.steps().collect()
    }
}

/// A weight of a sum: a number or an encoded vector.
#[derive(FromPyObject)]
enum Weight {
    Vector(Py<Plaintext>),
    Number(f64),
}

fn slots<'a>(c: &ckks::Context, x: &'a PyReadonlyArray1<f64>) -> PyResult<&'a [f64]> {
    let x = x.as_slice().map_err(|_| PyValueError::new_err("the vector must be contiguous"))?;
    if x.len() > c.slots() {
        return Err(PyValueError::new_err(format!("{} values do not fit in {} slots", x.len(), c.slots())));
    }
    let largest = x.iter().fold(0.0_f64, |m, v| if v.is_nan() { f64::INFINITY } else { m.max(v.abs()) });
    if largest * c.scale(c.top()) >= 2_f64.powi(95) {
        return Err(PyValueError::new_err("the vector has values that are too large or not finite"));
    }
    Ok(x)
}

#[pymethods]
impl Context {
    #[new]
    fn new(
        py: Python,
        n: usize,
        depth: usize,
        scale_bits: u32,
        base_bits: u32,
        special: usize,
        special_bits: u32,
    ) -> PyResult<Self> {
        let shape = ckks::Shape { n, depth, scale_bits, base_bits, special, special_bits };
        let context = run(py, || ckks::Context::new(shape));
        context.map(Self).ok_or_else(|| PyValueError::new_err("no primes for these parameters"))
    }

    /// Number of slots.
    #[getter]
    fn slots(&self) -> usize {
        self.0.slots()
    }

    /// Bits of the whole modulus.
    #[getter]
    fn modulus_bits(&self) -> u32 {
        self.0.chain().modulus_bits()
    }

    /// Bytes of one evaluation key, stored.
    #[getter]
    fn bytes_per_key(&self) -> usize {
        ckks::EvaluationKeys::bytes_per_key(self.0.chain())
    }

    /// A new secret key.
    fn secret_key(&self, py: Python) -> SecretKey {
        SecretKey(run(py, || ckks::Secret::random(&self.0)))
    }

    /// The evaluation keys, with the rotations by `steps` slots.
    fn evaluation_keys(&self, py: Python, secret: &SecretKey, steps: Vec<usize>) -> EvaluationKeys {
        EvaluationKeys(run(py, || ckks::EvaluationKeys::new(&self.0, &secret.0, &steps)))
    }

    /// Reads `SecretKey.to_bytes()`.
    fn load_secret_key(&self, data: &[u8]) -> PyResult<SecretKey> {
        ckks::Secret::from_bytes(&self.0, data).map(SecretKey).map_err(|_| malformed("a secret key"))
    }

    /// Reads `EvaluationKeys.to_bytes()`.
    fn load_evaluation_keys(&self, py: Python, data: &[u8]) -> PyResult<EvaluationKeys> {
        let keys = run(py, || ckks::EvaluationKeys::from_bytes(&self.0, data));
        keys.map(EvaluationKeys).map_err(|_| malformed("evaluation keys"))
    }

    /// Reads `Ciphertext.to_bytes()`.
    fn load_ciphertext(&self, py: Python, data: &[u8]) -> PyResult<Ciphertext> {
        let x = run(py, || ckks::Ciphertext::from_bytes(&self.0, data));
        x.map(Ciphertext).map_err(|_| malformed("a ciphertext"))
    }

    /// Encrypts a vector. Missing slots are zero.
    fn encrypt(&self, py: Python, secret: &SecretKey, x: PyReadonlyArray1<f64>) -> PyResult<Ciphertext> {
        let x = slots(&self.0, &x)?;
        Ok(Ciphertext(run(py, || self.0.encrypt(&secret.0, x))))
    }

    /// Decrypts every slot.
    fn decrypt<'py>(&self, py: Python<'py>, secret: &SecretKey, x: &Ciphertext) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, run(py, || self.0.decrypt(&secret.0, &x.0)))
    }

    /// Encodes a public vector for the operations of one level.
    fn encode(&self, py: Python, x: PyReadonlyArray1<f64>, level: usize) -> PyResult<Plaintext> {
        let x = slots(&self.0, &x)?;
        if level > self.0.top() {
            return Err(PyValueError::new_err("there is no such level"));
        }
        Ok(Plaintext(run(py, || self.0.encode(x, level))))
    }

    fn add(&self, py: Python, x: &Ciphertext, y: &Ciphertext) -> PyResult<Ciphertext> {
        run(py, || self.0.add(&x.0, &y.0)).map(Ciphertext).map_err(refuse)
    }

    fn sub(&self, py: Python, x: &Ciphertext, y: &Ciphertext) -> PyResult<Ciphertext> {
        run(py, || self.0.sub(&x.0, &y.0)).map(Ciphertext).map_err(refuse)
    }

    fn neg(&self, py: Python, x: &Ciphertext) -> Ciphertext {
        Ciphertext(run(py, || self.0.neg(&x.0)))
    }

    fn add_number(&self, py: Python, x: &Ciphertext, y: f64) -> Ciphertext {
        Ciphertext(run(py, || self.0.add_number(&x.0, y)))
    }

    /// `x + y`, with `y` encoded at the level of `x`.
    fn add_plain(&self, py: Python, x: &Ciphertext, y: &Plaintext) -> PyResult<Ciphertext> {
        run(py, || self.0.add_plain(&x.0, &y.0)).map(Ciphertext).map_err(refuse)
    }

    /// `x - y`, with `y` encoded at the level of `x`.
    fn sub_plain(&self, py: Python, x: &Ciphertext, y: &Plaintext) -> PyResult<Ciphertext> {
        run(py, || self.0.sub_plain(&x.0, &y.0)).map(Ciphertext).map_err(refuse)
    }

    /// `x` at a lower level.
    fn at_level(&self, py: Python, x: &Ciphertext, level: usize) -> PyResult<Ciphertext> {
        run(py, || self.0.at_level(&x.0, level)).map(Ciphertext).map_err(refuse)
    }

    /// The sum of `weight * x`, with one rescaling: computed at `level`, the result is one level lower. The terms may
    /// come from any level from there up. Vectors are encoded at `level`.
    fn weighted_sum(
        &self,
        py: Python,
        terms: Vec<Py<Ciphertext>>,
        weights: Vec<Weight>,
        level: usize,
    ) -> PyResult<Ciphertext> {
        if terms.is_empty() || terms.len() != weights.len() {
            return Err(PyValueError::new_err("a sum needs one weight for each term"));
        }
        let sum = || self.0.weighted_sum(&weighted(&terms, &weights), level);
        run(py, sum).map(Ciphertext).map_err(refuse)
    }

    /// The sum of `x * y` over the pairs, with one relinearization and one rescaling.
    fn sum_of_products(
        &self,
        py: Python,
        keys: &EvaluationKeys,
        pairs: Vec<(Py<Ciphertext>, Py<Ciphertext>)>,
    ) -> PyResult<Ciphertext> {
        if pairs.is_empty() {
            return Err(PyValueError::new_err("a sum needs at least one product"));
        }
        let sum = || {
            let pairs: Vec<_> = pairs.iter().map(|(x, y)| (&x.get().0, &y.get().0)).collect();
            self.0.sum_of_products(&keys.0, &pairs)
        };
        run(py, sum).map(Ciphertext).map_err(refuse)
    }

    /// The sum of `x * y` over the pairs and of `weight * x` over the terms, with one relinearization and one rescaling:
    /// computed at `level`, the result is one level lower. The ciphertexts may come from any level from there up.
    #[pyo3(signature = (keys, pairs, terms, weights, level))]
    #[allow(clippy::too_many_arguments)]
    fn sum(
        &self,
        py: Python,
        keys: &EvaluationKeys,
        pairs: Vec<(Py<Ciphertext>, Py<Ciphertext>)>,
        terms: Vec<Py<Ciphertext>>,
        weights: Vec<Weight>,
        level: usize,
    ) -> PyResult<Ciphertext> {
        if terms.len() != weights.len() || pairs.is_empty() && terms.is_empty() {
            return Err(PyValueError::new_err("a sum needs something to add, and one weight for each term"));
        }
        let sum = || {
            let pairs: Vec<_> = pairs.iter().map(|(x, y)| (&x.get().0, &y.get().0)).collect();
            self.0.sum(&keys.0, &pairs, &weighted(&terms, &weights), level)
        };
        run(py, sum).map(Ciphertext).map_err(refuse)
    }

    /// Rotates the slots to the left.
    fn rotate(&self, py: Python, keys: &EvaluationKeys, x: &Ciphertext, k: usize) -> PyResult<Ciphertext> {
        run(py, || self.0.rotate(&keys.0, &x.0, k)).map(Ciphertext).map_err(refuse)
    }
}

fn weighted<'a>(terms: &'a [Py<Ciphertext>], weights: &'a [Weight]) -> Vec<(&'a ckks::Ciphertext, ckks::Weight<'a>)> {
    let weight = |w: &'a Weight| match w {
        Weight::Number(w) => ckks::Weight::Number(*w),
        Weight::Vector(p) => ckks::Weight::Vector(&p.get().0),
    };
    terms.iter().zip(weights).map(|(x, w)| (&x.get().0, weight(w))).collect()
}

/// Adds the submodule `ckks`.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "ckks")?;
    m.add_function(wrap_pyfunction!(set_threads, &m)?)?;
    m.add_function(wrap_pyfunction!(threads, &m)?)?;
    m.add_function(wrap_pyfunction!(choose, &m)?)?;
    m.add_class::<Context>()?;
    m.add_class::<SecretKey>()?;
    m.add_class::<EvaluationKeys>()?;
    m.add_class::<Ciphertext>()?;
    m.add_class::<Plaintext>()?;
    parent.add_submodule(&m)
}
