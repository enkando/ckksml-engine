//! Keys that several parties hold together.
//!
//! The secret key is the sum of one secret for each party, so nobody can decrypt alone. The protocol is the one of
//! Mouchet, Troncoso-Pastoriza, Bossuat and Hubaux (PETS 2021), for parties and a server that follow it:
//!
//! 1. Each party draws its secret and sends its shares of the joint keys. The server adds them.
//! 2. Each party uses the sums to compute its share of the second half of the relinearization key.
//!
//! Each party then encrypts with the joint public key. To give a result to one party, every party sends a share that
//! moves the ciphertext from the joint secret to the secret of that party. A share has wide errors, which hide the
//! secret of the party that computed it.
//!
//! The random polynomials that the parties have in common come from the public seed of the session.

use rayon::prelude::*;

use super::cipher::Ciphertext;
use super::context::Context;
use super::integers::{Integers, Masks};
use super::keys::{EvaluationKeys, Secret, Step, SwitchKey, errors, normalized, rotation_target, uniform};
use super::memory::Rows;
use crate::sample::{Seed, WideGaussian};

/// Why a step of the protocol is not possible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShareError {
    /// The bytes are not the message of this step, for these parameters.
    Malformed,
    /// An earlier step is missing, or this one was already done.
    OutOfOrder,
    /// There is no party with this number.
    NoParty(usize),
    /// The errors of a share must have between 2 and 45 bits.
    Noise,
}

impl std::fmt::Display for ShareError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Malformed => write!(f, "a message of the shared keys is malformed or has other parameters"),
            Self::OutOfOrder => write!(f, "the steps of the shared keys are out of order"),
            Self::NoParty(k) => write!(f, "there is no party {k}"),
            Self::Noise => write!(f, "the noise of a decryption share must have between 2 and 45 bits"),
        }
    }
}

impl std::error::Error for ShareError {}

/// Encryptions of zero over every prime: `b + a s` is a small error.
pub(super) struct PublicKey {
    pub(super) seed: Seed,
    pub(super) b: Rows,
    a: Rows,
}

impl PublicKey {
    pub(super) fn from_rows(c: &Context, seed: Seed, b: Rows) -> Self {
        Self { a: uniform(c, &seed, 0, c.tables().len()), seed, b }
    }

    /// The rows `b` for the rows `a` of `seed`.
    fn share(c: &Context, seed: &Seed, secret: &Secret) -> Rows {
        let a = uniform(c, seed, 0, c.tables().len());
        let mut b = Rows::unspecified(a.len());
        let masks = Masks { a: &a, s: &secret.rows, plain: None };
        c.transform(&errors(c, &Seed::random(), 0), Some(&masks), &mut b);
        b
    }
}

/// The first message of a party.
pub(super) struct FirstShare {
    /// The public key of the party's own secret.
    pub(super) own: PublicKey,
    /// Its share of the joint public key.
    pub(super) public: Rows,
    /// For each digit, the encryptions of the secret and of zero from which the relinearization key is made.
    pub(super) relinearization: Vec<[Rows; 2]>,
    /// For each rotation, its share of the key.
    pub(super) rotations: Vec<Vec<Rows>>,
}

/// The answer of the server to the first messages.
pub(super) struct Joint {
    pub(super) public: PublicKey,
    pub(super) relinearization: Vec<[Rows; 2]>,
    pub(super) own: Vec<PublicKey>,
}

/// The common seeds of a session: public key, relinearization key, then one for each rotation.
fn common(session: &Seed, k: usize) -> Seed {
    session.derived(if k == 0 { 1 } else { 1 + k as u64 })
}

/// The sums of the shares of the public key, of the relinearization key and of the rotation keys.
type Sums = (Rows, Vec<[Rows; 2]>, Vec<Vec<Rows>>);

/// What one party knows.
pub struct Party {
    secret: Secret,
    /// Its temporary secret, between the two rounds.
    temporary: Option<Secret>,
    joint: Option<Joint>,
}

/// What the server knows between the two rounds.
pub struct Coordinator {
    parties: usize,
    relinearization: Vec<[Rows; 2]>,
    rotations: Vec<(usize, SwitchKey)>,
}

/// `x += y`.
fn add(c: &Context, x: &mut Rows, y: &Rows) {
    add_for(c, |row| row, x, y);
}

/// `x += y`, with the primes that `table` gives for each row.
fn add_for(c: &Context, table: impl Fn(usize) -> usize + Sync + Send, x: &mut Rows, y: &Rows) {
    let n = c.size();
    c.for_rows(x, |i, row| {
        let m = c.tables()[table(i)].modulus();
        row.iter_mut().zip(&y[i * n..]).for_each(|(x, &y)| *x = m.add(*x, y));
    });
}

/// `x += y z`.
fn add_product(c: &Context, x: &mut Rows, y: &[u64], z: &[u64]) {
    let n = c.size();
    c.for_rows(x, |i, row| {
        let m = c.tables()[i].modulus();
        row.iter_mut().zip(&y[i * n..]).zip(&z[i * n..]).for_each(|((x, &y), &z)| *x = m.add(*x, m.mul(y, z)));
    });
}

/// The transform of `x` over the first `count` primes.
fn transformed(c: &Context, x: &Integers, count: usize) -> Rows {
    let mut rows = Rows::unspecified(count * c.size());
    c.transform(x, None, &mut rows);
    rows
}

impl Party {
    /// Draws the secret of a party. Also returns its first message, for the server. Every party and the server use the
    /// same `session` and the same rotations.
    pub fn new(c: &Context, session: &Seed, steps: &[Step]) -> (Self, Vec<u8>) {
        let (secret, temporary) = (Secret::random(c), Secret::random(c));
        let seed = Seed::random();
        let own = PublicKey { b: PublicKey::share(c, &seed, &secret), a: Rows::unspecified(0), seed };
        let relinearization = common(session, 0);
        let top = c.count(c.top());
        let secrets = SwitchKey::shares(c, top, &relinearization, Some(&secret.rows), &temporary.rows);
        let zeros = SwitchKey::shares(c, top, &relinearization, None, &secret.rows);
        let rotation = |&Step { by, level }: &Step| {
            let target = rotation_target(c, &secret, by);
            SwitchKey::shares(c, c.count(level), &common(session, by), Some(&secret.rows), &target)
        };
        let share = FirstShare {
            own,
            public: PublicKey::share(c, &session.derived(0), &secret),
            relinearization: secrets.into_iter().zip(zeros).map(|(x, y)| [x, y]).collect(),
            rotations: normalized(c, steps).iter().map(rotation).collect(),
        };
        let message = share.to_bytes();
        (Self { secret, temporary: Some(temporary), joint: None }, message)
    }

    /// Reads the answer of the server. The result is the second message of the party.
    pub fn answer(&mut self, c: &Context, answer: &[u8]) -> Result<Vec<u8>, ShareError> {
        let joint = Joint::from_bytes(c, answer).map_err(|_| ShareError::Malformed)?;
        let temporary = self.temporary.take().ok_or(ShareError::OutOfOrder)?;
        let (n, noise) = (c.size(), Seed::random());
        let share = |(j, [secrets, zeros]): (usize, &[Rows; 2])| {
            // two errors: this is the sum of the two shares of the protocol
            let mut e = errors(c, &noise, 2 * j as u64);
            e.add(&errors(c, &noise, 2 * j as u64 + 1));
            let mut out = transformed(c, &e, c.tables().len());
            add_product(c, &mut out, secrets, &self.secret.rows);
            c.for_rows(&mut out, |i, row| {
                let (m, at) = (c.tables()[i].modulus(), i * n..(i + 1) * n);
                let secrets = self.secret.rows[at.clone()].iter().zip(&temporary.rows[at.clone()]);
                for ((x, &z), (&s, &u)) in row.iter_mut().zip(&zeros[at]).zip(secrets) {
                    *x = m.add(*x, m.mul(m.sub(s, u), z));
                }
            });
            out
        };
        let shares: Vec<Rows> = joint.relinearization.par_iter().enumerate().map(share).collect();
        self.joint = Some(Joint { relinearization: Vec::new(), ..joint });
        Ok(super::bytes::second_share(&shares))
    }

    fn joint(&self) -> Result<&Joint, ShareError> {
        self.joint.as_ref().ok_or(ShareError::OutOfOrder)
    }

    /// Encrypts under the joint key, at the top level. Missing slots are zero.
    pub fn encrypt(&self, c: &Context, slots: &[f64]) -> Result<Ciphertext, ShareError> {
        let (key, level) = (&self.joint()?.public, c.top());
        let (mask, noise) = (Secret::random(c), Seed::random());
        let part = |rows: &Rows, stream: u64| {
            let mut x = transformed(c, &errors(c, &noise, stream), c.tables().len());
            add_product(c, &mut x, rows, &mask.rows);
            c.lower(&mut x, level); // the errors are divided by the special primes
            x
        };
        let (mut c0, c1) = (part(&key.b, 0), part(&key.a, 1));
        add(c, &mut c0, &transformed(c, &c.integers(slots, c.scale(level)), c.count(level)));
        Ok(Ciphertext { level, c0, c1, seed: None })
    }

    /// The slots of a ciphertext that was moved to the secret of this party.
    pub fn decrypt(&self, c: &Context, x: &Ciphertext) -> Vec<f64> {
        c.decrypt(&self.secret, x)
    }

    /// The share of this party that moves `x` to the secret of party `target`. The errors have standard deviation
    /// `2^noise_bits`.
    pub fn share(&self, c: &Context, x: &Ciphertext, target: usize, noise_bits: f64) -> Result<Vec<u8>, ShareError> {
        let key = self.joint()?.own.get(target).ok_or(ShareError::NoParty(target))?;
        if !(2.0..=45.0).contains(&noise_bits) {
            return Err(ShareError::Noise);
        }
        let (count, mask, noise) = (c.count(x.level), Secret::random(c), Seed::random());
        let errors_of_share = WideGaussian::new(noise_bits.exp2()).values(&noise, 0, c.size());
        let mut wide = transformed(c, &Integers::rounded(&errors_of_share), count);
        add_product(c, &mut wide, &x.c1, &self.secret.rows);
        add_product(c, &mut wide, &key.b, &mask.rows);
        let mut other = transformed(c, &errors(c, &noise, 1), count);
        add_product(c, &mut other, &key.a, &mask.rows);
        Ok(super::bytes::decryption_share(x.level, [&wide, &other]))
    }
}

impl Coordinator {
    /// Adds the first messages, one for each party in their order. Also returns the answer for every party.
    pub fn new(c: &Context, session: &Seed, steps: &[Step], messages: &[&[u8]]) -> Result<(Self, Vec<u8>), ShareError> {
        let steps = normalized(c, steps);
        let mut own = Vec::with_capacity(messages.len());
        let mut total: Option<Sums> = None;
        for message in messages {
            let share = FirstShare::from_bytes(c, message, &steps).map_err(|_| ShareError::Malformed)?;
            own.push(share.own);
            let Some((public, relinearization, rotations)) = &mut total else {
                total = Some((share.public, share.relinearization, share.rotations));
                continue;
            };
            add(c, public, &share.public);
            for (x, y) in relinearization.iter_mut().flatten().zip(share.relinearization.iter().flatten()) {
                add(c, x, y);
            }
            for ((x, y), step) in rotations.iter_mut().zip(&share.rotations).zip(&steps) {
                x.iter_mut().zip(y).for_each(|(x, y)| add_for(c, |row| c.table_of_row(row, c.count(step.level)), x, y));
            }
        }
        let (public, relinearization, rotations) = total.filter(|_| messages.len() > 1).ok_or(ShareError::Malformed)?;
        let key = |(step, b): (&Step, _)| {
            (step.by, SwitchKey::from_rows(c, c.count(step.level), common(session, step.by), b))
        };
        let rotations = steps.iter().zip(rotations).map(key).collect();
        let joint = Joint {
            public: PublicKey { seed: session.derived(0), b: public, a: Rows::unspecified(0) },
            relinearization,
            own,
        };
        let answer = joint.to_bytes();
        Ok((Self { parties: messages.len(), relinearization: joint.relinearization, rotations }, answer))
    }

    /// Adds the second messages. The result is the joint keys of the server.
    pub fn finish(self, c: &Context, messages: &[&[u8]]) -> Result<EvaluationKeys, ShareError> {
        if messages.len() != self.parties {
            return Err(ShareError::Malformed);
        }
        let mut total: Option<Vec<Rows>> = None;
        for message in messages {
            let share = super::bytes::read_second_share(c, message).map_err(|_| ShareError::Malformed)?;
            match &mut total {
                Some(total) => total.iter_mut().zip(&share).for_each(|(x, y)| add(c, x, y)),
                None => total = Some(share),
            }
        }
        let b = total.ok_or(ShareError::Malformed)?;
        let negated = |[_, mut zeros]: [Rows; 2]| {
            c.for_rows(&mut zeros, |i, row| {
                let m = c.tables()[i].modulus();
                row.iter_mut().for_each(|x| *x = m.neg(*x));
            });
            zeros
        };
        let a = self.relinearization.into_iter().map(negated);
        Ok(EvaluationKeys::from_switch_keys(
            c,
            SwitchKey::from_both(c.count(c.top()), b.into_iter().zip(a)),
            self.rotations,
        ))
    }
}

/// Moves `x` from the joint secret to the secret of the party for which every party computed its share.
pub fn combine_shares(c: &Context, x: &Ciphertext, shares: &[&[u8]]) -> Result<Ciphertext, ShareError> {
    let mut out: Option<Ciphertext> = None;
    for share in shares {
        let (level, [c0, c1]) = super::bytes::read_decryption_share(c, share).map_err(|_| ShareError::Malformed)?;
        if level != x.level {
            return Err(ShareError::Malformed);
        }
        match &mut out {
            Some(out) => {
                add(c, &mut out.c0, &c0);
                add(c, &mut out.c1, &c1);
            }
            None => out = Some(Ciphertext { level, c0, c1, seed: None }),
        }
    }
    let mut out = out.ok_or(ShareError::Malformed)?;
    add(c, &mut out.c0, &x.c0);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ckks::chain::Shape;
    use crate::ckks::cipher::Weight;

    fn context() -> Context {
        let shape = Shape { n: 1 << 11, depth: 3, scale_bits: 45, base_bits: 60, special: 2, special_bits: 50 };
        Context::new(shape, None).unwrap()
    }

    fn session(c: &Context, count: usize, steps: &[Step]) -> (Vec<Party>, EvaluationKeys) {
        let seed = Seed::random();
        let (mut parties, first): (Vec<_>, Vec<_>) = (0..count).map(|_| Party::new(c, &seed, steps)).unzip();
        let first: Vec<&[u8]> = first.iter().map(Vec::as_slice).collect();
        let (server, answer) = Coordinator::new(c, &seed, steps, &first).unwrap();
        let second: Vec<_> = parties.iter_mut().map(|p| p.answer(c, &answer).unwrap()).collect();
        let second: Vec<&[u8]> = second.iter().map(Vec::as_slice).collect();
        (parties, server.finish(c, &second).unwrap())
    }

    fn result(c: &Context, parties: &[Party], x: &Ciphertext, target: usize, bits: f64) -> Ciphertext {
        let shares: Vec<_> = parties.iter().map(|p| p.share(c, x, target, bits).unwrap()).collect();
        combine_shares(c, x, &shares.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap()
    }

    #[test]
    fn a_joint_computation_reaches_only_its_party() {
        let mut c = context();
        for vectors in [true, false] {
            if !vectors {
                c.without_vectors();
            }
            let (parties, keys) = session(&c, 3, &[Step { by: 1, level: 3 }, Step { by: 5, level: 2 }]);
            let keys = EvaluationKeys::from_bytes(&c, &keys.to_bytes()).unwrap();
            let x: Vec<Vec<f64>> =
                (0..3).map(|p| (0..c.slots()).map(|i| ((i * (p + 2)) as f64 * 0.1).sin()).collect()).collect();
            let y: Vec<_> = parties.iter().zip(&x).map(|(p, x)| p.encrypt(&c, x).unwrap()).collect();
            let sum = c.add(&c.add(&y[0], &y[1]).unwrap(), &y[2]).unwrap();
            let square = c.sum(&keys, &[(&sum, &sum)], &[(&sum, Weight::Number(0.5))], 3).unwrap();
            let rotated = c.rotate(&keys, &square, 5).unwrap();
            let expected = |i: usize| {
                let s: f64 = x.iter().map(|x| x[(i + 5) % c.slots()]).sum();
                s * s + 0.5 * s
            };
            let error =
                |got: Vec<f64>| got.iter().enumerate().map(|(i, g)| (g - expected(i)).abs()).fold(0.0, f64::max);
            for target in 0..3 {
                let moved = result(&c, &parties, &rotated, target, 20.0);
                assert!(error(parties[target].decrypt(&c, &moved)) < 1e-4);
                assert!(error(parties[(target + 1) % 3].decrypt(&c, &moved)) > 1.0);
            }
            // without the others, a party reads nothing
            assert!(parties.iter().all(|p| error(p.decrypt(&c, &rotated)) > 1.0));
        }
    }

    #[test]
    fn the_noise_of_the_shares_has_the_requested_size() {
        let c = context();
        let (parties, _) = session(&c, 2, &[]);
        let x = parties[0].encrypt(&c, &[]).unwrap();
        let slots = parties[1].decrypt(&c, &result(&c, &parties, &x, 1, 30.0));
        let deviation = (slots.iter().map(|x| x * x).sum::<f64>() / slots.len() as f64).sqrt();
        // half of the energy of the errors is in the real parts of the slots
        let expected = 2_f64.powi(30) / c.scale(3) * (2.0 * c.slots() as f64).sqrt();
        assert!((deviation / expected - 1.0).abs() < 0.15, "{deviation:e} {expected:e}");
    }

    #[test]
    fn wrong_messages_and_steps_are_refused() {
        let c = context();
        let seed = Seed::random();
        let (mut party, first) = Party::new(&c, &seed, &c.steps(&[1]));
        assert_eq!(party.encrypt(&c, &[1.0]).err(), Some(ShareError::OutOfOrder));
        let new = |messages: &[&[u8]], steps: &[usize]| Coordinator::new(&c, &seed, &c.steps(steps), messages).err();
        assert_eq!(new(&[&first], &[1]), Some(ShareError::Malformed));
        assert_eq!(new(&[&first, &first], &[1, 2]), Some(ShareError::Malformed));
        assert_eq!(new(&[&first, &first[1..]], &[1]), Some(ShareError::Malformed));
        let (server, answer) = Coordinator::new(&c, &seed, &c.steps(&[1]), &[&first, &first]).unwrap();
        assert_eq!(party.answer(&c, &first), Err(ShareError::Malformed));
        let second = party.answer(&c, &answer).unwrap();
        assert_eq!(party.answer(&c, &answer), Err(ShareError::OutOfOrder));
        assert_eq!(server.finish(&c, &[&second]).err(), Some(ShareError::Malformed));
        let x = party.encrypt(&c, &[1.0]).unwrap();
        assert_eq!(party.share(&c, &x, 2, 30.0), Err(ShareError::NoParty(2)));
        assert_eq!(party.share(&c, &x, 0, f64::NAN), Err(ShareError::Noise));
        let share = party.share(&c, &x, 0, 30.0).unwrap();
        let lower = c.at_level(&x, 1).unwrap();
        assert_eq!(combine_shares(&c, &lower, &[&share]).err(), Some(ShareError::Malformed));
        assert_eq!(combine_shares(&c, &x, &[]).err(), Some(ShareError::Malformed));
    }
}
