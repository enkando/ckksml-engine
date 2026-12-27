//! The operations on ciphertexts that ckksml runs its model programs with.

mod multiparty;
mod program;

use std::sync::{Arc, RwLock};

use ckksml_engine::ckks::{self, Error};
use ckksml_engine::security::Security;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use zeroize::Zeroizing;

/// Threads of the operations. `None` is one thread for each processor.
static POOL: RwLock<Option<Arc<rayon::ThreadPool>>> = RwLock::new(None);

/// Sets the number of threads of the operations (0: one for each processor).
#[pyfunction]
fn set_threads(count: usize) -> PyResult<()> {
    *POOL.write().expect("no thread panics while it holds the pool") = Some(new_pool(count)?);
    Ok(())
}

/// The number of threads of the operations.
#[pyfunction]
fn threads() -> usize {
    let pool = POOL.read().expect("no thread panics while it holds the pool");
    pool.as_ref().map_or_else(rayon::current_num_threads, |p| p.current_num_threads())
}

/// Bytes of the stack of each thread. A thread that waits inside an operation of a program can start another one, up to 32.
const STACK: usize = 16 << 20;

fn new_pool(count: usize) -> PyResult<Arc<rayon::ThreadPool>> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(count).stack_size(STACK).build();
    pool.map(Arc::new).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Runs without the Python lock, on the chosen threads.
fn run<T: Send>(py: Python, f: impl FnOnce() -> T + Send) -> T {
    py.detach(|| {
        let pool = POOL.read().expect("no thread panics while it holds the pool").clone();
        let pool = pool.or_else(|| {
            let mut chosen = POOL.write().expect("no thread panics while it holds the pool");
            if chosen.is_none() {
                *chosen = new_pool(0).ok();
            }
            chosen.clone()
        });
        match pool {
            Some(pool) => pool.install(f),
            None => f(), // the system gives no more threads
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
struct SecretKey(ckks::Secret, ckks::Shape);

/// Keys with which a server multiplies and rotates.
#[pyclass(module = "ckksml_engine.ckks", frozen)]
struct EvaluationKeys(ckks::EvaluationKeys, ckks::Shape);

/// Encrypted vector.
#[pyclass(module = "ckksml_engine.ckks", frozen)]
struct Ciphertext(ckks::Ciphertext, ckks::Shape);

/// Public vector for the operations of one level. An operation encodes it when it needs it.
#[pyclass(module = "ckksml_engine.ckks", frozen)]
struct Plaintext(ckks::Constant, ckks::Shape);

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
    /// Bytes of the values.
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

    /// The rotations that the keys allow, as pairs of slots and highest level.
    fn steps(&self) -> Vec<(usize, usize)> {
        self.0.steps().map(|step| (step.by, step.level)).collect()
    }
}

/// A rotation: its slots, or its slots and the highest level where it happens.
#[derive(FromPyObject)]
enum Rotation {
    AnyLevel(usize),
    UpTo(usize, usize),
}

fn steps(c: &ckks::Context, rotations: &[Rotation]) -> Vec<ckks::Step> {
    let step = |rotation: &Rotation| match *rotation {
        Rotation::AnyLevel(by) => ckks::Step { by, level: c.top() },
        Rotation::UpTo(by, level) => ckks::Step { by, level },
    };
    rotations.iter().map(step).collect()
}

/// A weight of a sum: a number or an encoded vector.
#[derive(FromPyObject)]
enum Weight {
    Vector(Py<Plaintext>),
    Number(f64),
}

/// A copy of a vector, checked. Python code of other threads may change the array while the engine runs.
fn slots(c: &ckks::Context, x: &PyReadonlyArray1<f64>) -> PyResult<Zeroizing<Vec<f64>>> {
    let x = Zeroizing::new(x.as_array().to_vec());
    if x.len() > c.slots() {
        return Err(PyValueError::new_err(format!("{} values do not fit in {} slots", x.len(), c.slots())));
    }
    check_values(c, &x)?;
    Ok(x)
}

fn check_values(c: &ckks::Context, x: &[f64]) -> PyResult<()> {
    let largest = x.iter().fold(0.0_f64, |m, v| if v.is_nan() { f64::INFINITY } else { m.max(v.abs()) });
    if largest * c.scale(c.top()) >= 2_f64.powi(95) {
        return Err(PyValueError::new_err("the vector has values that are too large or not finite"));
    }
    Ok(())
}

impl Context {
    /// Refuses an object of another context.
    fn check(&self, shapes: impl IntoIterator<Item = ckks::Shape>) -> PyResult<()> {
        let ours = self.0.chain().shape;
        if shapes.into_iter().all(|shape| shape == ours) {
            return Ok(());
        }
        Err(PyValueError::new_err("an object belongs to a context with other parameters"))
    }

    fn ciphertext(&self, x: ckks::Ciphertext) -> Ciphertext {
        Ciphertext(x, self.0.chain().shape)
    }

    /// Runs an operation on ciphertexts.
    fn compute(
        &self,
        py: Python,
        f: impl FnOnce(&ckks::Context) -> Result<ckks::Ciphertext, ckks::Error> + Send,
    ) -> PyResult<Ciphertext> {
        run(py, || f(&self.0)).map(|x| self.ciphertext(x)).map_err(refuse)
    }
}

/// The parameters of everything in a sum.
fn shapes(
    pairs: &[(Py<Ciphertext>, Py<Ciphertext>)],
    terms: &[Py<Ciphertext>],
    weights: &[Weight],
) -> Vec<ckks::Shape> {
    let vectors = weights.iter().filter_map(|w| match w {
        Weight::Vector(p) => Some(p.get().1),
        Weight::Number(_) => None,
    });
    let factors = pairs.iter().flat_map(|(x, y)| [x, y]);
    factors.chain(terms).map(|x| x.get().1).chain(vectors).collect()
}

#[pymethods]
impl Context {
    /// `security` is the number of bits that the parameters must reach, or `None` to accept any, for tests only.
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python,
        n: usize,
        depth: usize,
        scale_bits: u32,
        base_bits: u32,
        special: usize,
        special_bits: u32,
        security: Option<u32>,
    ) -> PyResult<Self> {
        let security = security_level(security)?;
        let shape = ckks::Shape { n, depth, scale_bits, base_bits, special, special_bits };
        let context = run(py, || ckks::Context::new(shape, security));
        context.map(Self).ok_or_else(|| PyValueError::new_err("these parameters are impossible or not secure enough"))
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

    /// `key_bytes()`, for the versions of ckksml that ask for it.
    #[getter]
    fn bytes_per_key(&self) -> usize {
        self.key_bytes(None)
    }

    /// Bytes, stored, of the key of a rotation at `level`, or by default of the key of the products.
    #[pyo3(signature = (level = None))]
    fn key_bytes(&self, level: Option<usize>) -> usize {
        ckks::EvaluationKeys::bytes_per_key(&self.0, level.unwrap_or(self.0.top()))
    }

    /// A new secret key.
    fn secret_key(&self, py: Python) -> SecretKey {
        SecretKey(run(py, || ckks::Secret::random(&self.0)), self.0.chain().shape)
    }

    /// The evaluation keys, with the `rotations`: numbers of slots, or pairs of slots and the highest level where the
    /// rotation happens. A lower level makes a smaller key.
    fn evaluation_keys(&self, py: Python, secret: &SecretKey, rotations: Vec<Rotation>) -> PyResult<EvaluationKeys> {
        self.check([secret.1])?;
        let steps = steps(&self.0, &rotations);
        Ok(EvaluationKeys(run(py, || ckks::EvaluationKeys::new(&self.0, &secret.0, &steps)), secret.1))
    }

    /// Reads `SecretKey.to_bytes()`.
    fn load_secret_key(&self, data: &[u8]) -> PyResult<SecretKey> {
        let key = ckks::Secret::from_bytes(&self.0, data).map_err(|_| malformed("a secret key"))?;
        Ok(SecretKey(key, self.0.chain().shape))
    }

    /// Reads `EvaluationKeys.to_bytes()`.
    fn load_evaluation_keys(&self, py: Python, data: &[u8]) -> PyResult<EvaluationKeys> {
        let keys = run(py, || ckks::EvaluationKeys::from_bytes(&self.0, data));
        Ok(EvaluationKeys(keys.map_err(|_| malformed("evaluation keys"))?, self.0.chain().shape))
    }

    /// Reads `Ciphertext.to_bytes()`.
    fn load_ciphertext(&self, py: Python, data: &[u8]) -> PyResult<Ciphertext> {
        let x = run(py, || ckks::Ciphertext::from_bytes(&self.0, data));
        x.map(|x| self.ciphertext(x)).map_err(|_| malformed("a ciphertext"))
    }

    /// Encrypts a vector. Missing slots are zero.
    fn encrypt(&self, py: Python, secret: &SecretKey, x: PyReadonlyArray1<f64>) -> PyResult<Ciphertext> {
        self.check([secret.1])?;
        let x = slots(&self.0, &x)?;
        Ok(self.ciphertext(run(py, || self.0.encrypt(&secret.0, &x))))
    }

    /// The rotations with which a server separates `count` vectors of `period` values.
    fn unpacking_steps(&self, period: usize, count: usize) -> Vec<usize> {
        self.0.unpacking_steps(period, count)
    }

    /// Encrypts the rows of an array in as few ciphertexts as possible. The number of columns is a power of two, and
    /// `unpack` gives one ciphertext for each row, which repeats it in all the slots.
    fn encrypt_packed(&self, py: Python, secret: &SecretKey, rows: PyReadonlyArray2<f64>) -> PyResult<Vec<Ciphertext>> {
        self.check([secret.1])?;
        let rows = rows.as_array();
        let period = rows.ncols();
        if rows.nrows() == 0 || self.0.packed_vectors(period) == 0 {
            return Err(PyValueError::new_err("the slots cannot repeat rows of this length"));
        }
        let values = Zeroizing::new(rows.iter().copied().collect::<Vec<_>>());
        check_values(&self.0, &values)?;
        let packed = run(py, || self.0.encrypt_packed(&secret.0, &values.chunks_exact(period).collect::<Vec<_>>()));
        Ok(packed.into_iter().map(|x| self.ciphertext(x)).collect())
    }

    /// Separates the `count` rows of `period` values that `encrypt_packed` encrypted. With `wanted`, a boolean for each
    /// row, the others are not computed, and `None` takes their places.
    #[pyo3(signature = (keys, packed, period, count, wanted=None))]
    fn unpack(
        &self,
        py: Python,
        keys: &EvaluationKeys,
        packed: Vec<Py<Ciphertext>>,
        period: usize,
        count: usize,
        wanted: Option<Vec<bool>>,
    ) -> PyResult<Vec<Option<Ciphertext>>> {
        self.check(shapes(&[], &packed, &[]).into_iter().chain([keys.1]))?;
        let most = self.0.packed_vectors(period);
        if most == 0 || count.div_ceil(most) != packed.len() {
            return Err(refuse(Error::OtherPacking)); // before memory for `count` rows
        }
        let wanted = wanted.unwrap_or_else(|| vec![true; count]);
        if wanted.len() != count {
            return Err(PyValueError::new_err("wanted must have one value for each row"));
        }
        let rows = run(py, || {
            let packed: Vec<_> = packed.iter().map(|x| x.get().0.clone()).collect();
            self.0.unpack(&keys.0, &packed, period, count, &wanted)
        });
        Ok(rows.map_err(refuse)?.into_iter().map(|x| x.map(|x| self.ciphertext(x))).collect())
    }

    /// Decrypts every slot. The errors in the values depend on the secret key: add noise to them before you show them to
    /// anyone else.
    fn decrypt<'py>(&self, py: Python<'py>, secret: &SecretKey, x: &Ciphertext) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.check([secret.1, x.1])?;
        Ok(PyArray1::from_vec(py, run(py, || self.0.decrypt(&secret.0, &x.0))))
    }

    /// A public vector for the operations of one level.
    fn encode(&self, x: PyReadonlyArray1<f64>, level: usize) -> PyResult<Plaintext> {
        let x = slots(&self.0, &x)?;
        if level > self.0.top() {
            return Err(PyValueError::new_err("there is no such level"));
        }
        Ok(Plaintext(ckks::Constant::new(x.to_vec(), level), self.0.chain().shape))
    }

    fn add(&self, py: Python, x: &Ciphertext, y: &Ciphertext) -> PyResult<Ciphertext> {
        self.check([x.1, y.1])?;
        self.compute(py, |c| c.add(&x.0, &y.0))
    }

    fn sub(&self, py: Python, x: &Ciphertext, y: &Ciphertext) -> PyResult<Ciphertext> {
        self.check([x.1, y.1])?;
        self.compute(py, |c| c.sub(&x.0, &y.0))
    }

    fn neg(&self, py: Python, x: &Ciphertext) -> PyResult<Ciphertext> {
        self.check([x.1])?;
        self.compute(py, |c| Ok(c.neg(&x.0)))
    }

    fn add_number(&self, py: Python, x: &Ciphertext, y: f64) -> PyResult<Ciphertext> {
        self.check([x.1])?;
        self.compute(py, |c| c.add_number(&x.0, y))
    }

    /// `x + y`, with `y` encoded at the level of `x`.
    fn add_plain(&self, py: Python, x: &Ciphertext, y: &Plaintext) -> PyResult<Ciphertext> {
        self.check([x.1, y.1])?;
        self.compute(py, |c| c.add_plain(&x.0, &y.0.encode(c)))
    }

    /// `x - y`, with `y` encoded at the level of `x`.
    fn sub_plain(&self, py: Python, x: &Ciphertext, y: &Plaintext) -> PyResult<Ciphertext> {
        self.check([x.1, y.1])?;
        self.compute(py, |c| c.sub_plain(&x.0, &y.0.encode(c)))
    }

    /// `x` at a lower level.
    fn at_level(&self, py: Python, x: &Ciphertext, level: usize) -> PyResult<Ciphertext> {
        self.check([x.1])?;
        self.compute(py, |c| c.at_level(&x.0, level))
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
        self.check(shapes(&[], &terms, &weights))?;
        self.compute(py, |c| c.weighted_sum(&weighted(&terms, &weights, &encoded(c, &weights)), level))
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
        self.check(shapes(&pairs, &[], &[]).into_iter().chain([keys.1]))?;
        self.compute(py, |c| {
            let pairs: Vec<_> = pairs.iter().map(|(x, y)| (&x.get().0, &y.get().0)).collect();
            c.sum_of_products(&keys.0, &pairs)
        })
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
        self.check(shapes(&pairs, &terms, &weights).into_iter().chain([keys.1]))?;
        self.compute(py, |c| {
            let pairs: Vec<_> = pairs.iter().map(|(x, y)| (&x.get().0, &y.get().0)).collect();
            c.sum(&keys.0, &pairs, &weighted(&terms, &weights, &encoded(c, &weights)), level)
        })
    }

    /// Rotates the slots to the left.
    fn rotate(&self, py: Python, keys: &EvaluationKeys, x: &Ciphertext, k: usize) -> PyResult<Ciphertext> {
        self.check([keys.1, x.1])?;
        self.compute(py, |c| c.rotate(&keys.0, &x.0, k))
    }
}

fn weighted<'a>(
    terms: &'a [Py<Ciphertext>],
    weights: &[Weight],
    encoded: &'a [Option<ckks::Plain>],
) -> Vec<(&'a ckks::Ciphertext, ckks::Weight<'a>)> {
    let weight = |(w, encoded): (&Weight, &'a Option<ckks::Plain>)| match (w, encoded) {
        (_, Some(vector)) => ckks::Weight::Vector(vector),
        (Weight::Number(w), _) => ckks::Weight::Number(*w),
        (Weight::Vector(_), None) => unreachable!("every vector is encoded"),
    };
    terms.iter().zip(weights.iter().zip(encoded)).map(|(x, w)| (&x.get().0, weight(w))).collect()
}

/// The encodings of the weights that are vectors.
fn encoded(c: &ckks::Context, weights: &[Weight]) -> Vec<Option<ckks::Plain>> {
    let encode = |w: &Weight| match w {
        Weight::Number(_) => None,
        Weight::Vector(p) => Some(p.get().0.encode(c)),
    };
    weights.iter().map(encode).collect()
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
    multiparty::register(&m)?;
    program::register(&m)?;
    parent.add_submodule(&m)
}
