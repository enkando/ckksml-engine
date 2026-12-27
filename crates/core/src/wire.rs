//! Bytes of the objects that are stored or sent.
//!
//! Every object starts with four magic bytes, the format version and the kind of object. Numbers are little-endian, and
//! residues take [`MAX_BITS`] bits each. Reading never trusts a length: it is compared with the bytes that are left
//! before anything is allocated.

use crate::modulus::MAX_BITS;

const MAGIC: [u8; 4] = *b"cken";
const VERSION: u8 = 1;

/// What the bytes hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    /// Public description of a model for its clients.
    LinearSpec = 1,
    /// Description and secret key of a client.
    LinearClient = 2,
    /// Model of a server.
    LinearServer = 3,
    /// Encrypted samples.
    LinearRequest = 4,
    /// Encrypted scores.
    LinearResponse = 5,
    /// Parameters of a computation.
    Shape = 6,
    /// Secret key.
    Secret = 7,
    /// Keys of a server.
    EvaluationKeys = 8,
    /// Encrypted vector.
    Ciphertext = 9,
    /// First message of a party that shares a key.
    FirstShare = 10,
    /// Answer of the server to the first messages.
    JointKeys = 11,
    /// Second message of a party.
    SecondShare = 12,
    /// Share of a decryption.
    DecryptionShare = 13,
}

/// The bytes are not an object of the expected kind and version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Malformed;

/// Builds the bytes of an object.
pub struct Writer(Vec<u8>);

impl Writer {
    /// Starts an object.
    pub fn new(kind: Kind) -> Self {
        Self::with_capacity(kind, 0)
    }

    /// Starts an object with `capacity` bytes more. An object with a secret must not grow beyond them, because the
    /// memory that it leaves behind is not erased.
    pub fn with_capacity(kind: Kind, capacity: usize) -> Self {
        let mut out = Vec::with_capacity(6 + capacity);
        out.extend(MAGIC);
        out.extend([VERSION, kind as u8]);
        Self(out)
    }

    /// Appends raw bytes.
    pub fn bytes(&mut self, x: &[u8]) -> &mut Self {
        self.0.extend_from_slice(x);
        self
    }

    /// Appends a length or a small number.
    pub fn number(&mut self, x: usize) -> &mut Self {
        self.bytes(&(x as u64).to_le_bytes())
    }

    /// Appends floating-point numbers, without their count.
    pub fn floats(&mut self, x: &[f64]) -> &mut Self {
        x.iter().for_each(|v| self.0.extend(v.to_le_bytes()));
        self
    }

    /// Appends residues below `2^MAX_BITS`, without their count.
    pub fn residues(&mut self, x: &[u64]) -> &mut Self {
        debug_assert!(x.iter().all(|v| v >> MAX_BITS == 0));
        self.0.reserve(x.len() * 25 / 4 + 1);
        let (blocks, rest) = x.as_chunks();
        blocks.iter().for_each(|&block| self.0.extend(pack(block)));
        if !rest.is_empty() {
            let mut block = [0; 4];
            block[..rest.len()].copy_from_slice(rest);
            self.0.extend(&pack(block)[..(rest.len() * MAX_BITS as usize).div_ceil(8)]);
        }
        self
    }

    /// The finished bytes.
    pub fn finish(self) -> Vec<u8> {
        self.0
    }
}

/// Reads the bytes of an object.
pub struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    /// Checks the start of an object.
    pub fn new(data: &'a [u8], kind: Kind) -> Result<Self, Malformed> {
        let mut reader = Self(data);
        let start = reader.bytes(6)?;
        if start[..4] == MAGIC && start[4] == VERSION && start[5] == kind as u8 { Ok(reader) } else { Err(Malformed) }
    }

    /// The next `count` bytes.
    pub fn bytes(&mut self, count: usize) -> Result<&'a [u8], Malformed> {
        let (head, tail) = self.0.split_at_checked(count).ok_or(Malformed)?;
        self.0 = tail;
        Ok(head)
    }

    /// The next bytes, as an array.
    pub fn array<const N: usize>(&mut self) -> Result<[u8; N], Malformed> {
        self.bytes(N)?.try_into().map_err(|_| Malformed)
    }

    /// The next length or small number.
    pub fn number(&mut self) -> Result<usize, Malformed> {
        usize::try_from(u64::from_le_bytes(self.array()?)).map_err(|_| Malformed)
    }

    /// The next `count` floating-point numbers.
    pub fn floats(&mut self, count: usize) -> Result<Vec<f64>, Malformed> {
        let raw = self.bytes(count.checked_mul(8).ok_or(Malformed)?)?;
        Ok(raw.as_chunks().0.iter().map(|&b| f64::from_le_bytes(b)).collect())
    }

    /// The next `count` residues, below `2^MAX_BITS`.
    pub fn residues(&mut self, count: usize) -> Result<Vec<u64>, Malformed> {
        let raw = self.packed(count)?;
        let mut out = vec![0; count];
        unpack_all(raw, &mut out)?;
        Ok(out)
    }

    /// The bytes of the next `count` residues, for [`unpack_all`].
    pub fn packed(&mut self, count: usize) -> Result<&'a [u8], Malformed> {
        self.bytes(count.checked_mul(MAX_BITS as usize).ok_or(Malformed)?.div_ceil(8))
    }

    /// Ends the reading: nothing may be left.
    pub fn finish(self) -> Result<(), Malformed> {
        if self.0.is_empty() { Ok(()) } else { Err(Malformed) }
    }
}

/// Four residues of 50 bits in 25 bytes.
fn pack([a, b, c, d]: [u64; 4]) -> [u8; 25] {
    let mut out = [0; 25];
    out[..8].copy_from_slice(&(a | b << 50).to_le_bytes());
    out[8..16].copy_from_slice(&(b >> 14 | c << 36).to_le_bytes());
    out[16..24].copy_from_slice(&(c >> 28 | d << 22).to_le_bytes());
    out[24] = (d >> 42) as u8;
    out
}

/// Writes the residues of [`Reader::packed`] in `out`.
pub fn unpack_all(raw: &[u8], out: &mut [u64]) -> Result<(), Malformed> {
    let (blocks, rest) = raw.as_chunks();
    let (out, last) = out.as_chunks_mut();
    blocks.iter().zip(out).for_each(|(block, out)| *out = unpack(block));
    if rest.is_empty() {
        return Ok(());
    }
    let mut block = [0; 25];
    block[..rest.len()].copy_from_slice(rest);
    let end = unpack(&block);
    let (values, padding) = end.split_at(last.len());
    last.copy_from_slice(values);
    // the padding of the last byte must be zero, so equal objects have equal bytes
    if padding.iter().all(|&x| x == 0) { Ok(()) } else { Err(Malformed) }
}

/// Undoes [`pack`].
fn unpack(x: &[u8; 25]) -> [u64; 4] {
    // the residue starts at bit 8 * byte + shift
    let read = |byte: usize, shift: u32| {
        let word = u64::from_le_bytes(x[byte..byte + 8].try_into().expect("eight bytes"));
        word >> shift & ((1 << MAX_BITS) - 1)
    };
    [read(0, 0), read(6, 2), read(12, 4), read(17, 14)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_survive_the_round_trip() {
        let top = (1 << MAX_BITS) - 1;
        for count in 0..20 {
            let residues: Vec<u64> = (0..count).map(|i| if i % 3 == 0 { top } else { i * 0x1234_5678_9abc }).collect();
            let mut w = Writer::new(Kind::LinearRequest);
            w.number(7).floats(&[1.5, -0.0]).residues(&residues).bytes(b"end");
            let data = w.finish();
            assert_eq!(data.len(), 6 + 8 + 16 + (count as usize * 50).div_ceil(8) + 3);
            let mut r = Reader::new(&data, Kind::LinearRequest).unwrap();
            assert_eq!(r.number(), Ok(7));
            assert_eq!(r.floats(2), Ok(vec![1.5, -0.0]));
            assert_eq!(r.residues(count as usize), Ok(residues));
            assert_eq!(r.bytes(3), Ok(&b"end"[..]));
            assert_eq!(r.finish(), Ok(()));
        }
    }

    #[test]
    fn residues_are_consecutive_bits() {
        let x: Vec<u64> = (1..=11_u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 14).collect();
        let mut w = Writer::new(Kind::LinearRequest);
        w.residues(&x);
        let data = &w.finish()[6..];
        let bit = |i: usize| u64::from(data[i / 8] >> (i % 8) & 1);
        for (i, &v) in x.iter().enumerate() {
            assert_eq!(v, (0..50).map(|j| bit(50 * i + j) << j).sum::<u64>());
        }
    }

    #[test]
    fn wrong_objects_are_refused() {
        let data = Writer::new(Kind::LinearSpec).finish();
        assert!(Reader::new(&data, Kind::LinearSpec).is_ok());
        assert!(Reader::new(&data, Kind::LinearClient).is_err());
        assert!(Reader::new(&data[..5], Kind::LinearSpec).is_err());
        let mut newer = data.clone();
        newer[4] += 1;
        assert!(Reader::new(&newer, Kind::LinearSpec).is_err());
        let mut r = Reader::new(&data, Kind::LinearSpec).unwrap();
        assert!(r.residues(usize::MAX).is_err() && r.floats(usize::MAX).is_err() && r.residues(1).is_err());
    }

    #[test]
    fn padding_must_be_zero() {
        let mut w = Writer::new(Kind::LinearRequest);
        w.residues(&[5]);
        let mut data = w.finish();
        *data.last_mut().unwrap() |= 0x80;
        assert_eq!(Reader::new(&data, Kind::LinearRequest).unwrap().residues(1), Err(Malformed));
    }
}
