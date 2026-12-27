//! Bytes of the parameters, keys and ciphertexts.

use rayon::prelude::*;
use zeroize::Zeroizing;

use super::chain::{Chain, Shape};
use super::cipher::Ciphertext;
use super::context::Context;
use super::keys::{EvaluationKeys, Rotation, Secret, SwitchKey};
use super::memory::Rows;
use super::multiparty::{FirstShare, Joint, PublicKey};
use crate::sample::Seed;
use crate::wire::{Kind, Malformed, Reader, Writer, unpack_all};

/// Writes residues, row after row.
fn write_rows(w: &mut Writer, rows: &[u64]) {
    w.residues(rows);
}

/// Reads the first `count` rows, and checks every residue.
fn read_rows(c: &Context, r: &mut Reader, count: usize) -> Result<Rows, Malformed> {
    let n = c.size(); // a multiple of 4: every row starts at a byte
    let raw = r.packed(count.checked_mul(n).ok_or(Malformed)?)?;
    let mut rows = Rows::unspecified(count * n);
    let read = |(i, (row, raw)): (usize, (&mut [u64], &[u8]))| {
        let q = c.tables()[i].modulus().value();
        unpack_all(raw, row)?;
        if row.iter().fold(true, |valid, &x| valid & (x < q)) { Ok(()) } else { Err(Malformed) }
    };
    rows.par_chunks_exact_mut(n).zip(raw.par_chunks_exact(raw.len() / count)).enumerate().try_for_each(read)?;
    Ok(rows)
}

impl Shape {
    /// The bytes to send. They are public.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::new(Kind::Shape);
        let sizes = [self.scale_bits, self.base_bits, self.special_bits].map(|bits| bits as usize);
        let numbers = [self.n, self.depth, sizes[0], sizes[1], self.special, sizes[2]];
        numbers.into_iter().for_each(|x| {
            w.number(x);
        });
        w.finish()
    }

    /// Reads [`Shape::to_bytes`]. The numbers are checked by [`Chain::new`].
    pub fn from_bytes(data: &[u8]) -> Result<Self, Malformed> {
        let mut r = Reader::new(data, Kind::Shape)?;
        let mut small = || r.number().and_then(|x| u32::try_from(x).map_err(|_| Malformed));
        let [n, depth, scale_bits, base_bits] = [small()?, small()?, small()?, small()?];
        let [special, special_bits] = [small()?, small()?];
        r.finish()?;
        let (n, depth, special) = (n as usize, depth as usize, special as usize);
        let shape = Self { n, depth, scale_bits, base_bits, special, special_bits };
        Chain::new(shape).map(|_| shape).ok_or(Malformed)
    }
}

impl Secret {
    /// The bytes to store. Anyone who reads them can decrypt.
    pub fn to_bytes(&self) -> Zeroizing<Vec<u8>> {
        let mut w = Writer::with_capacity(Kind::Secret, 32);
        w.bytes(self.seed().as_bytes());
        Zeroizing::new(w.finish())
    }

    /// Reads [`Secret::to_bytes`].
    pub fn from_bytes(c: &Context, data: &[u8]) -> Result<Self, Malformed> {
        let mut r = Reader::new(data, Kind::Secret)?;
        let seed = Seed::from_bytes(r.array()?);
        r.finish()?;
        Ok(Self::from_seed(c, seed))
    }
}

/// Reads rows over every prime, once for each digit.
fn read_parts(c: &Context, r: &mut Reader) -> Result<Vec<Rows>, Malformed> {
    c.chain().digits.iter().map(|_| read_rows(c, r, c.tables().len())).collect()
}

/// Reads two polynomials over every prime, once for each digit.
fn read_pairs(c: &Context, r: &mut Reader) -> Result<Vec<[Rows; 2]>, Malformed> {
    let count = c.tables().len();
    c.chain().digits.iter().map(|_| Ok([read_rows(c, r, count)?, read_rows(c, r, count)?])).collect()
}

impl PublicKey {
    fn write(&self, w: &mut Writer) {
        w.bytes(self.seed.as_bytes());
        write_rows(w, &self.b);
    }

    fn read(c: &Context, r: &mut Reader) -> Result<Self, Malformed> {
        let seed = Seed::from_bytes(r.array()?);
        Ok(Self::from_rows(c, seed, read_rows(c, r, c.tables().len())?))
    }
}

impl FirstShare {
    pub(super) fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::new(Kind::FirstShare);
        w.number(self.rotations.len());
        self.own.write(&mut w);
        write_rows(&mut w, &self.public);
        let keys = self.relinearization.iter().flatten().chain(self.rotations.iter().flatten());
        keys.for_each(|rows| write_rows(&mut w, rows));
        w.finish()
    }

    /// Reads a message with the shares of `rotations` rotations.
    pub(super) fn from_bytes(c: &Context, data: &[u8], rotations: usize) -> Result<Self, Malformed> {
        let mut r = Reader::new(data, Kind::FirstShare)?;
        if r.number()? != rotations {
            return Err(Malformed);
        }
        let own = PublicKey::read(c, &mut r)?;
        let public = read_rows(c, &mut r, c.tables().len())?;
        let relinearization = read_pairs(c, &mut r)?;
        let rotations = (0..rotations).map(|_| read_parts(c, &mut r)).collect::<Result<_, _>>()?;
        r.finish()?;
        Ok(Self { own, public, relinearization, rotations })
    }
}

impl Joint {
    pub(super) fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::new(Kind::JointKeys);
        w.number(self.own.len());
        self.public.write(&mut w);
        self.relinearization.iter().flatten().for_each(|rows| write_rows(&mut w, rows));
        self.own.iter().for_each(|key| key.write(&mut w));
        w.finish()
    }

    pub(super) fn from_bytes(c: &Context, data: &[u8]) -> Result<Self, Malformed> {
        let mut r = Reader::new(data, Kind::JointKeys)?;
        let parties = r.number()?;
        let public = PublicKey::read(c, &mut r)?;
        let relinearization = read_pairs(c, &mut r)?;
        let own = (0..parties).map(|_| PublicKey::read(c, &mut r)).collect::<Result<_, _>>()?;
        r.finish()?;
        Ok(Self { public, relinearization, own })
    }
}

/// The second message of a party.
pub(super) fn second_share(parts: &[Rows]) -> Vec<u8> {
    let mut w = Writer::new(Kind::SecondShare);
    parts.iter().for_each(|rows| write_rows(&mut w, rows));
    w.finish()
}

/// Reads [`second_share`].
pub(super) fn read_second_share(c: &Context, data: &[u8]) -> Result<Vec<Rows>, Malformed> {
    let mut r = Reader::new(data, Kind::SecondShare)?;
    let parts = read_parts(c, &mut r)?;
    r.finish()?;
    Ok(parts)
}

/// The share of a decryption at `level`.
pub(super) fn decryption_share(level: usize, rows: [&Rows; 2]) -> Vec<u8> {
    let mut w = Writer::new(Kind::DecryptionShare);
    w.number(level);
    rows.into_iter().for_each(|rows| write_rows(&mut w, rows));
    w.finish()
}

/// Reads [`decryption_share`].
pub(super) fn read_decryption_share(c: &Context, data: &[u8]) -> Result<(usize, [Rows; 2]), Malformed> {
    let mut r = Reader::new(data, Kind::DecryptionShare)?;
    let level = r.number()?;
    if level > c.top() {
        return Err(Malformed);
    }
    let rows = [read_rows(c, &mut r, c.count(level))?, read_rows(c, &mut r, c.count(level))?];
    r.finish()?;
    Ok((level, rows))
}

impl SwitchKey {
    fn write(&self, w: &mut Writer) {
        w.number(usize::from(self.seed.is_some()));
        match &self.seed {
            Some(seed) => {
                w.bytes(seed.as_bytes());
                self.parts.iter().for_each(|part| write_rows(w, &part.b));
            }
            None => self.parts.iter().flat_map(|part| [&part.b, &part.a]).for_each(|rows| write_rows(w, rows)),
        }
    }

    fn read(c: &Context, r: &mut Reader) -> Result<Self, Malformed> {
        match r.number()? {
            1 => {
                let seed = Seed::from_bytes(r.array()?);
                Ok(Self::from_rows(c, seed, read_parts(c, r)?))
            }
            0 => Ok(Self::from_both(read_pairs(c, r)?.into_iter().map(|[b, a]| (b, a)))),
            _ => Err(Malformed),
        }
    }
}

impl EvaluationKeys {
    /// The bytes to send to the server. They are public.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::new(Kind::EvaluationKeys);
        w.number(self.rotations.len());
        self.relinearization.write(&mut w);
        for (&k, rotation) in &self.rotations {
            w.number(k);
            rotation.key.write(&mut w);
        }
        w.finish()
    }

    /// Reads [`EvaluationKeys::to_bytes`].
    pub fn from_bytes(c: &Context, data: &[u8]) -> Result<Self, Malformed> {
        let mut r = Reader::new(data, Kind::EvaluationKeys)?;
        let count = r.number()?;
        if count >= c.slots() {
            return Err(Malformed);
        }
        let relinearization = SwitchKey::read(c, &mut r)?;
        let mut rotations = std::collections::BTreeMap::new();
        for _ in 0..count {
            let k = r.number()?;
            if k == 0 || k >= c.slots() || rotations.last_key_value().is_some_and(|(&last, _)| k <= last) {
                return Err(Malformed);
            }
            let key = SwitchKey::read(c, &mut r)?;
            rotations.insert(k, Rotation { key, order: c.permutation(c.rotation(k)) });
        }
        r.finish()?;
        Ok(Self { relinearization, rotations })
    }

    /// Bytes of one key in [`EvaluationKeys::to_bytes`].
    pub fn bytes_per_key(chain: &Chain) -> usize {
        let residues = chain.digits.len() * (chain.primes.len() + chain.special.len()) * chain.shape.n;
        40 + residues * crate::modulus::MAX_BITS as usize / 8
    }
}

impl Ciphertext {
    /// The bytes to send.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::new(Kind::Ciphertext);
        w.number(self.level).number(usize::from(self.seed.is_some()));
        write_rows(&mut w, &self.c0);
        match &self.seed {
            Some(seed) => {
                w.bytes(seed.as_bytes());
            }
            None => write_rows(&mut w, &self.c1),
        }
        w.finish()
    }

    /// Reads [`Ciphertext::to_bytes`].
    pub fn from_bytes(c: &Context, data: &[u8]) -> Result<Self, Malformed> {
        let mut r = Reader::new(data, Kind::Ciphertext)?;
        let (level, seeded) = (r.number()?, r.number()?);
        if level > c.top() || seeded > 1 {
            return Err(Malformed);
        }
        let count = c.count(level);
        let c0 = read_rows(c, &mut r, count)?;
        let (c1, seed) = if seeded == 1 {
            let seed = Seed::from_bytes(r.array()?);
            (super::keys::uniform(c, &seed, 0, count), Some(seed))
        } else {
            (read_rows(c, &mut r, count)?, None)
        };
        r.finish()?;
        Ok(Self { level, c0, c1, seed })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_survives_the_bytes() {
        let shape = Shape { n: 1 << 10, depth: 2, scale_bits: 40, base_bits: 60, special: 2, special_bits: 50 };
        assert_eq!(Shape::from_bytes(&shape.to_bytes()), Ok(shape));
        let c = Context::new(shape, None).unwrap();
        let s = Secret::from_bytes(&c, &Secret::random(&c).to_bytes()).unwrap();
        let keys = EvaluationKeys::new(&c, &s, &[3, 700]);
        let sent = keys.to_bytes();
        assert_eq!(sent.len(), 14 + 3 * EvaluationKeys::bytes_per_key(c.chain()) + 16);
        let keys = EvaluationKeys::from_bytes(&c, &sent).unwrap();
        let x: Vec<f64> = (0..512).map(f64::from).collect();
        let fresh = c.encrypt(&s, &x);
        let bytes = fresh.to_bytes();
        assert!(bytes.len() < fresh.c0.len() * 50 / 8 + 100); // half of a ciphertext
        let received = Ciphertext::from_bytes(&c, &bytes).unwrap();
        let y = c.sum_of_products(&keys, &[(&received, &received)]).unwrap();
        let y = c.rotate(&keys, &Ciphertext::from_bytes(&c, &y.to_bytes()).unwrap(), 700).unwrap();
        let got = c.decrypt(&s, &y);
        assert!((0..512).all(|i| (got[i] - x[(i + 700) % 512].powi(2)).abs() < 1e-2));
    }

    #[test]
    fn damaged_bytes_are_refused() {
        let shape = Shape { n: 1 << 10, depth: 1, scale_bits: 40, base_bits: 60, special: 1, special_bits: 50 };
        let c = Context::new(shape, None).unwrap();
        let s = Secret::random(&c);
        let ciphertext = c.encrypt(&s, &[1.0]).to_bytes();
        let keys = EvaluationKeys::new(&c, &s, &[1]).to_bytes();
        for (data, read) in [
            (&ciphertext, (|c, d| Ciphertext::from_bytes(c, d).is_ok()) as fn(&Context, &[u8]) -> bool),
            (&keys, |c, d| EvaluationKeys::from_bytes(c, d).is_ok()),
        ] {
            assert!(read(&c, data));
            assert!(!read(&c, &data[..data.len() - 1]) && !read(&c, &[data.as_slice(), &[0]].concat()));
            assert!(!read(&c, &[]) && !read(&c, &data[..6]));
            for position in [0, 4, 5, 13] {
                let mut bad = data.clone();
                bad[position] ^= 0x80;
                assert!(!read(&c, &bad), "byte {position}");
            }
            let mut large = data.clone();
            large[60..67].fill(0xff); // a residue above its prime
            assert!(!read(&c, &large));
        }
        let mut shape = c.chain().shape.to_bytes();
        shape[13] = 1;
        assert_eq!(Shape::from_bytes(&shape), Err(Malformed));
    }
}
