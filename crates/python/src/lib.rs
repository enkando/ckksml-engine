//! Python interface of the engine. Objects travel as `bytes`; samples and scores are NumPy matrices.

mod ckks;

use ckksml_engine::linear;
use ckksml_engine::security::Security;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use zeroize::Zeroizing;

fn refuse(error: linear::Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn rows(x: &PyReadonlyArray2<f64>) -> Vec<Vec<f64>> {
    x.as_array().outer_iter().map(|row| row.to_vec()).collect()
}

/// Plan of the encrypted evaluation of `X @ weights.T + intercepts`.
///
/// Parameters
/// ----------
/// weights : ndarray of shape (n_outputs, n_features)
/// intercepts : ndarray of shape (n_outputs,)
/// lower, upper : ndarray of shape (n_features,)
///     Range of each feature. Samples are clipped to it.
/// precision : float
///     Largest error of a score.
/// security : {128, 192, 256}
///     Security against classical attacks, in bits.
#[pyclass(module = "ckksml_engine", frozen)]
struct LinearPlan(linear::Plan);

#[pymethods]
impl LinearPlan {
    #[new]
    #[pyo3(signature = (weights, intercepts, lower, upper, *, precision = 1e-9, security = 128))]
    fn new(
        weights: PyReadonlyArray2<f64>,
        intercepts: PyReadonlyArray1<f64>,
        lower: PyReadonlyArray1<f64>,
        upper: PyReadonlyArray1<f64>,
        precision: f64,
        security: u32,
    ) -> PyResult<Self> {
        let security = match security {
            128 => Security::Bits128,
            192 => Security::Bits192,
            256 => Security::Bits256,
            _ => return Err(PyValueError::new_err("security must be 128, 192 or 256")),
        };
        let vector = |x: &PyReadonlyArray1<f64>| x.as_array().to_vec();
        let (intercepts, lower, upper) = (vector(&intercepts), vector(&lower), vector(&upper));
        let plan = linear::Plan::new(&rows(&weights), &intercepts, &lower, &upper, precision, security);
        plan.map(Self).map_err(refuse)
    }

    /// Coefficients of the ring.
    #[getter]
    fn ring_size(&self) -> usize {
        self.0.ring_size()
    }

    /// Bits of the modulus.
    #[getter]
    fn modulus_bits(&self) -> u32 {
        self.0.modulus_bits()
    }

    /// Bound on the error of a score.
    #[getter]
    fn error(&self) -> f64 {
        self.0.error()
    }

    /// The public description of the model for `LinearClient.from_spec`.
    fn spec<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.spec().to_bytes())
    }

    /// A client with a new secret key.
    fn client(&self) -> LinearClient {
        LinearClient(self.0.client())
    }

    /// The server of the model. It holds no key.
    fn server(&self) -> LinearServer {
        LinearServer(self.0.server())
    }
}

/// Encrypts samples and decrypts scores. Holds the secret key.
#[pyclass(module = "ckksml_engine", frozen)]
struct LinearClient(linear::Client);

#[pymethods]
impl LinearClient {
    /// A client with a new secret key, from `LinearPlan.spec()`.
    #[staticmethod]
    fn from_spec(data: &[u8]) -> PyResult<Self> {
        Ok(Self(linear::Spec::from_bytes(data).map_err(refuse)?.client()))
    }

    /// Reads `to_bytes()`.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        linear::Client::from_bytes(data).map(Self).map_err(refuse)
    }

    /// The bytes to store. They contain the secret key: anyone who reads them can decrypt.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.to_bytes())
    }

    /// Encrypts a matrix of samples, of shape (n_samples, n_features).
    fn encrypt<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<f64>) -> PyResult<Bound<'py, PyBytes>> {
        let x = Zeroizing::new(rows(&x));
        let request = py.detach(|| self.0.encrypt(&x).map(|r| r.to_bytes())).map_err(refuse)?;
        Ok(PyBytes::new(py, &request))
    }

    /// Decrypts a response into scores of shape (n_samples, n_outputs). Their errors depend on the secret key: add noise
    /// to them before you show them to anyone else.
    fn decrypt<'py>(&self, py: Python<'py>, response: &[u8]) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let decrypt = || {
            let response = linear::Response::from_bytes(response)?;
            Ok((response.samples(), self.0.decrypt(&response)?))
        };
        let (samples, scores) = py.detach(decrypt).map_err(refuse)?;
        let columns = scores.len() / samples;
        PyArray1::from_vec(py, scores).reshape([samples, columns])
    }
}

/// Computes encrypted scores. Holds the model and no key.
#[pyclass(module = "ckksml_engine", frozen)]
struct LinearServer(linear::Server);

#[pymethods]
impl LinearServer {
    /// Reads `to_bytes()`.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        linear::Server::from_bytes(data).map(Self).map_err(refuse)
    }

    /// The bytes to store. They contain the model.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.to_bytes())
    }

    /// Computes the response to a request of `LinearClient.encrypt`.
    fn run<'py>(&self, py: Python<'py>, request: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
        let run = || Ok(self.0.run(&linear::Request::from_bytes(request)?)?.to_bytes());
        let response = py.detach(run).map_err(refuse)?;
        Ok(PyBytes::new(py, &response))
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<LinearPlan>()?;
    m.add_class::<LinearClient>()?;
    m.add_class::<LinearServer>()?;
    ckks::register(m)
}
