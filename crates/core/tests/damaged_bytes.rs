//! Random damage to every object that the engine reads.
//!
//! Whoever sends bytes to a client or a server may choose them. Reading must answer with an error or with an object that
//! has exactly those bytes, and computing with that object must not panic. `CKKSML_FUZZ_SECONDS` sets the time for each
//! kind of object, and `CKKSML_FUZZ_SEED` the start of the random numbers; the message of a failure gives both.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Duration, Instant};

use ckksml_engine::ckks::{Ciphertext, Context, Coordinator, EvaluationKeys, Party, Secret, Shape, combine_shares};
use ckksml_engine::linear::{self, Plan};
use ckksml_engine::sample::Seed;
use ckksml_engine::security::Security;

/// Small random numbers for the damage (SplitMix64).
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }

    /// A position, more often near the start, where the lengths are.
    fn position(&mut self, len: usize) -> usize {
        let reach = if self.below(2) == 0 { len.min(80) } else { len };
        self.below(reach)
    }

    fn damage(&mut self, data: &mut Vec<u8>, others: &[Vec<u8>]) {
        const NUMBERS: [u64; 10] = [0, 1, 2, 7, 255, 1 << 31, 1 << 32, 1 << 61, i64::MAX as u64, u64::MAX];
        match self.below(8) {
            0 if !data.is_empty() => {
                let at = self.position(data.len());
                data[at] ^= 1 << self.below(8);
            }
            1 if !data.is_empty() => {
                let at = self.position(data.len());
                data[at] = self.next() as u8;
            }
            2 if data.len() >= 8 => {
                let at = self.position(data.len() - 7);
                let number = NUMBERS[self.below(NUMBERS.len())];
                data[at..at + 8].copy_from_slice(&number.to_le_bytes());
            }
            3 => data.truncate(self.below(data.len() + 1)),
            4 => (0..=self.below(40)).for_each(|_| data.push(self.next() as u8)),
            5 if !data.is_empty() => {
                let (from, to) = (self.position(data.len()), self.position(data.len()));
                data.drain(from.min(to)..from.max(to));
            }
            6 if !data.is_empty() => {
                let (from, at) = (self.below(data.len()), self.position(data.len()));
                let part = data[from..data.len().min(from + 64)].to_vec();
                data.splice(at..at, part);
            }
            _ => {
                // the start of one object and the end of another
                let other = &others[self.below(others.len())];
                let at = self.position(data.len().min(other.len()));
                data.truncate(at);
                data.extend_from_slice(&other[at..]);
            }
        }
    }
}

/// Damages `good` for the chosen time. `read` gets the bytes and whether they are the original ones.
fn attack(what: &str, good: &[Vec<u8>], others: &[Vec<u8>], read: impl Fn(&[u8]) -> bool) {
    let setting = |name| std::env::var(name).ok().and_then(|x| x.parse::<u64>().ok());
    let time = Duration::from_millis(setting("CKKSML_FUZZ_SECONDS").map_or(300, |s| 1000 * s));
    let seed = setting("CKKSML_FUZZ_SEED").unwrap_or_else(|| u64::from(std::process::id()));
    assert!(good.iter().all(|x| read(x)), "{what}: the original bytes are refused");
    let (start, mut dice, mut tries, mut accepted) = (Instant::now(), Dice(seed), 0_u64, 0_u64);
    while tries < 200 || start.elapsed() < time {
        let mut data = good[dice.below(good.len())].clone();
        (0..=dice.below(3)).for_each(|_| dice.damage(&mut data, others));
        let result = catch_unwind(AssertUnwindSafe(|| read(&data)));
        let Ok(read) = result else { panic!("{what}: panic with seed {seed}, try {tries}") };
        accepted += u64::from(read);
        tries += 1;
    }
    println!("{what}: {tries} tries, {accepted} accepted");
}

#[test]
fn damaged_vectors_and_keys() {
    let shape = Shape { n: 1 << 10, depth: 1, scale_bits: 40, base_bits: 50, special: 1, special_bits: 50 };
    let c = Context::new(shape, None).unwrap();
    let secret = Secret::random(&c);
    let keys = EvaluationKeys::new(&c, &secret, &c.steps(&[1, 512]));
    let fresh = c.encrypt(&secret, &[1.0, -2.0]);
    let product = c.sum_of_products(&keys, &[(&fresh, &fresh)]).unwrap();
    let ciphertexts = [fresh.to_bytes(), product.to_bytes()];
    let (keys_bytes, secret_bytes) = (keys.to_bytes(), secret.to_bytes().to_vec());

    let session = Seed::random();
    let (mut a, first_a) = Party::new(&c, &session, &c.steps(&[1]));
    let (_, first_b) = Party::new(&c, &session, &c.steps(&[1]));
    let (_, joint) = Coordinator::new(&c, &session, &c.steps(&[1]), &[&first_a, &first_b]).unwrap();
    let second = a.answer(&c, &joint).unwrap();
    let share = a.share(&c, &fresh, 0, 30.0).unwrap();

    let all = [
        ciphertexts[0].clone(),
        ciphertexts[1].clone(),
        keys_bytes.clone(),
        secret_bytes.clone(),
        shape.to_bytes(),
        first_a.clone(),
        joint.clone(),
        second.clone(),
        share.clone(),
    ];
    attack("ciphertext", &ciphertexts, &all, |data| {
        let Ok(x) = Ciphertext::from_bytes(&c, data) else { return false };
        assert_eq!(x.to_bytes(), data);
        c.decrypt(&secret, &x);
        let _ = c.sum_of_products(&keys, &[(&x, &fresh)]).and_then(|y| c.add(&x, &y));
        let _ = c.unpack(&keys, std::slice::from_ref(&x), 512, 1, &[true]);
        true
    });
    attack("evaluation keys", &[keys_bytes], &all, |data| {
        let Ok(keys) = EvaluationKeys::from_bytes(&c, data) else { return false };
        assert_eq!(keys.to_bytes(), data);
        c.rotate(&keys, &fresh, 0).unwrap();
        for step in keys.steps() {
            let x = c.at_level(&fresh, step.level).unwrap();
            c.rotate(&keys, &x, step.by).unwrap();
        }
        true
    });
    attack("secret key", &[secret_bytes], &all, |data| {
        Secret::from_bytes(&c, data).is_ok_and(|s| s.to_bytes().as_slice() == data)
    });
    attack("parameters", &[shape.to_bytes()], &all, |data| Shape::from_bytes(data).is_ok_and(|s| s.to_bytes() == data));
    attack("first message", std::slice::from_ref(&first_a), &all, |data| {
        Coordinator::new(&c, &session, &c.steps(&[1]), &[data, &first_b]).is_ok()
    });
    attack("second message", std::slice::from_ref(&second), &all, |data| {
        let (coordinator, _) = Coordinator::new(&c, &session, &c.steps(&[1]), &[&first_a, &first_b]).unwrap();
        coordinator.finish(&c, &[data, &second]).is_ok()
    });
    attack("share of a decryption", std::slice::from_ref(&share), &all, |data| {
        combine_shares(&c, &fresh, &[data, &share]).is_ok()
    });
}

#[test]
fn a_damaged_answer_to_the_parties() {
    let shape = Shape { n: 1 << 10, depth: 1, scale_bits: 40, base_bits: 50, special: 1, special_bits: 50 };
    let c = Context::new(shape, None).unwrap();
    let session = Seed::random();
    let [first, other] = [0; 2].map(|_| Party::new(&c, &session, &c.steps(&[1])).1);
    let (_, joint) = Coordinator::new(&c, &session, &c.steps(&[1]), &[&first, &other]).unwrap();
    let all = [first, joint.clone()];
    attack("joint keys", &[joint], &all, |data| Party::new(&c, &session, &c.steps(&[1])).0.answer(&c, data).is_ok());
}

#[test]
fn damaged_linear_models() {
    let (weights, lower, upper) = (vec![vec![0.5, -1.0, 2.0]; 2], vec![-1.0; 3], vec![1.0; 3]);
    let plan = Plan::new(&weights, &[0.1, 0.2], &lower, &upper, 1e-6, Security::Bits128).unwrap();
    let (client, server) = (plan.client(), plan.server());
    let samples = vec![vec![0.5, 0.25, -0.75]; 3];
    let request = client.encrypt(&samples).unwrap();
    let response = server.run(&request).unwrap();
    let bytes = [
        plan.spec().to_bytes(),
        client.to_bytes().to_vec(),
        server.to_bytes(),
        request.to_bytes(),
        response.to_bytes(),
    ];
    let [spec, stored, model, sent, answer] = &bytes;
    attack("description", std::slice::from_ref(spec), &bytes, |data| {
        let Ok(spec) = linear::Spec::from_bytes(data) else { return false };
        let _ = spec.client().encrypt(&samples);
        true
    });
    attack("client", std::slice::from_ref(stored), &bytes, |data| {
        let Ok(client) = linear::Client::from_bytes(data) else { return false };
        let _ = client.encrypt(&samples);
        let _ = client.decrypt(&response);
        true
    });
    attack("server", std::slice::from_ref(model), &bytes, |data| {
        let Ok(server) = linear::Server::from_bytes(data) else { return false };
        let _ = server.run(&request);
        true
    });
    attack("request", std::slice::from_ref(sent), &bytes, |data| {
        let Ok(request) = linear::Request::from_bytes(data) else { return false };
        server.run(&request).is_ok_and(|response| client.decrypt(&response).is_ok())
    });
    attack("response", std::slice::from_ref(answer), &bytes, |data| {
        linear::Response::from_bytes(data).is_ok_and(|response| client.decrypt(&response).is_ok())
    });
}
