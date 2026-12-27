//! The client of the engine for web browsers: keys, encryption and decryption. The server is not included.
//!
//! Bytes are the ones that the Python package reads and writes. The secret key stays in the memory of the page unless
//! the page asks for its bytes.

use ckksml_engine::security::Security;
use ckksml_engine::{ckks, linear};
use wasm_bindgen::prelude::*;
use zeroize::Zeroizing;

fn refuse(error: impl std::fmt::Display) -> JsError {
    JsError::new(&error.to_string())
}

fn malformed(what: &str) -> JsError {
    JsError::new(&format!("these bytes are not {what} for these parameters"))
}

/// Client of a linear model.
#[wasm_bindgen]
pub struct LinearClient(linear::Client);

#[wasm_bindgen]
impl LinearClient {
    /// A client with a new secret key, from the public description of the model.
    #[wasm_bindgen(js_name = fromSpec)]
    pub fn from_spec(data: &[u8]) -> Result<Self, JsError> {
        Ok(Self(linear::Spec::from_bytes(data).map_err(refuse)?.client()))
    }

    /// Reads `toBytes()`.
    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(data: &[u8]) -> Result<Self, JsError> {
        linear::Client::from_bytes(data).map(Self).map_err(refuse)
    }

    /// The bytes to store. They contain the secret key: anyone who reads them can decrypt.
    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.0.to_bytes().to_vec()
    }

    /// Encrypts samples, given one after the other with `features` values each.
    pub fn encrypt(&self, samples: Vec<f64>, features: usize) -> Result<Vec<u8>, JsError> {
        let samples = Zeroizing::new(samples);
        if features == 0 || samples.is_empty() || !samples.len().is_multiple_of(features) {
            return Err(JsError::new("the samples do not have this number of features"));
        }
        let rows = Zeroizing::new(samples.chunks(features).map(<[f64]>::to_vec).collect::<Vec<_>>());
        Ok(self.0.encrypt(&rows).map_err(refuse)?.to_bytes())
    }

    /// Decrypts a response into the scores, sample after sample.
    pub fn decrypt(&self, response: &[u8]) -> Result<Vec<f64>, JsError> {
        self.0.decrypt(&linear::Response::from_bytes(response).map_err(refuse)?).map_err(refuse)
    }
}

/// Client of the other models: vectors of slots under a secret key.
#[wasm_bindgen]
pub struct Client {
    context: ckks::Context,
    secret: ckks::Secret,
}

#[wasm_bindgen]
impl Client {
    /// A client with a new secret key, or with the one in `secret`. `security` is 128, 192 or 256 bits; 0 accepts any
    /// parameters, for tests only.
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n: usize,
        depth: usize,
        scale_bits: u32,
        base_bits: u32,
        special: usize,
        special_bits: u32,
        security: u32,
        secret: Option<Vec<u8>>,
    ) -> Result<Self, JsError> {
        let security = match security {
            0 => None,
            128 => Some(Security::Bits128),
            192 => Some(Security::Bits192),
            256 => Some(Security::Bits256),
            _ => return Err(JsError::new("security must be 128, 192, 256 or 0")),
        };
        let shape = ckks::Shape { n, depth, scale_bits, base_bits, special, special_bits };
        let context = ckks::Context::new(shape, security)
            .ok_or_else(|| JsError::new("these parameters are impossible or not secure enough"))?;
        let secret = match secret.map(Zeroizing::new) {
            Some(data) => ckks::Secret::from_bytes(&context, &data).map_err(|_| malformed("a secret key"))?,
            None => ckks::Secret::random(&context),
        };
        Ok(Self { context, secret })
    }

    /// Number of slots.
    #[wasm_bindgen(getter)]
    pub fn slots(&self) -> usize {
        self.context.slots()
    }

    /// The secret key, to store. Anyone who reads it can decrypt.
    #[wasm_bindgen(js_name = secretKey)]
    pub fn secret_key(&self) -> Vec<u8> {
        self.secret.to_bytes().to_vec()
    }

    /// The evaluation keys to send to the server, with the rotations by `steps` slots. `levels` are the highest levels
    /// where the server rotates by each of them, or empty for any level.
    #[wasm_bindgen(js_name = evaluationKeys)]
    pub fn evaluation_keys(&self, steps: &[u32], levels: &[u32]) -> Vec<u8> {
        let levels = levels.iter().map(|&level| level as usize).chain(std::iter::repeat(self.context.top()));
        let steps: Vec<_> = steps.iter().zip(levels).map(|(&k, level)| ckks::Step { by: k as usize, level }).collect();
        ckks::EvaluationKeys::new(&self.context, &self.secret, &steps).to_bytes()
    }

    /// Encrypts a vector. Missing slots are zero.
    pub fn encrypt(&self, values: Vec<f64>) -> Result<Vec<u8>, JsError> {
        let values = Zeroizing::new(values);
        if values.len() > self.context.slots() {
            return Err(JsError::new("the vector has more values than there are slots"));
        }
        self.check(&values)?;
        Ok(self.context.encrypt(&self.secret, &values).to_bytes())
    }

    /// Encrypts vectors of `period` values each, given one after the other, in as few ciphertexts as possible. The
    /// ciphertexts have the same length and follow one another. `period` is a power of two, and the server gets one
    /// ciphertext for each vector, which repeats it in all the slots.
    #[wasm_bindgen(js_name = encryptPacked)]
    pub fn encrypt_packed(&self, values: Vec<f64>, period: usize) -> Result<Vec<u8>, JsError> {
        let values = Zeroizing::new(values);
        if self.context.packed_vectors(period) == 0 || values.is_empty() || !values.len().is_multiple_of(period) {
            return Err(JsError::new("the slots cannot repeat vectors of this length"));
        }
        self.check(&values)?;
        let vectors: Vec<&[f64]> = values.chunks_exact(period).collect();
        let packed = self.context.encrypt_packed(&self.secret, &vectors);
        Ok(packed.iter().flat_map(ckks::Ciphertext::to_bytes).collect())
    }

    fn check(&self, values: &[f64]) -> Result<(), JsError> {
        let largest = values.iter().fold(0.0_f64, |m, v| if v.is_nan() { f64::INFINITY } else { m.max(v.abs()) });
        if largest * self.context.scale(self.context.top()) >= 2_f64.powi(95) {
            return Err(JsError::new("the vector has values that are too large or not finite"));
        }
        Ok(())
    }

    /// Decrypts every slot.
    pub fn decrypt(&self, ciphertext: &[u8]) -> Result<Vec<f64>, JsError> {
        let x = ckks::Ciphertext::from_bytes(&self.context, ciphertext).map_err(|_| malformed("a ciphertext"))?;
        Ok(self.context.decrypt(&self.secret, &x))
    }
}
