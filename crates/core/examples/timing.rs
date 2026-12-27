//! Looks for secrets in the time of the client's operations.
//!
//!     cargo run --release --example timing [seconds [part of a name]]
//!
//! Each operation is timed on a fixed secret and on random ones, in random order, and Welch's t-test compares the two
//! groups, as in dudect (Reparaz, Balasch and Verbauwhede, 2017). A value of |t| above 10 shows that the time depends
//! on the secret. A small value is no proof of the contrary: it says that this many measures did not see it.

use std::hint::black_box;
use std::time::{Duration, Instant};

use ckksml_engine::ckks::{Context, Secret, Shape};
use ckksml_engine::linear::{Plan, Request};
use ckksml_engine::sample::Seed;
use ckksml_engine::security::Security;

/// Above this value of |t|, the time depends on the secret.
const LIMIT: f64 = 10.0;

/// Bits and values in [-1, 1) for the test itself.
struct Random(u64);

impl Random {
    fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    fn value(&mut self) -> f64 {
        (self.bits() >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    }
}

/// Welch's t of the two groups, without the slowest tenth of all measures, which are interruptions.
fn compare(times: &[(bool, f64)]) -> f64 {
    let mut sorted: Vec<f64> = times.iter().map(|t| t.1).collect();
    sorted.sort_by(f64::total_cmp);
    let most = sorted[sorted.len() * 9 / 10];
    let moments = |fixed: bool| {
        let kept: Vec<f64> = times.iter().filter(|t| t.0 == fixed && t.1 <= most).map(|t| t.1).collect();
        let n = kept.len() as f64;
        let mean = kept.iter().sum::<f64>() / n;
        (mean, kept.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0) / n)
    };
    let ((a, u), (b, v)) = (moments(true), moments(false));
    (a - b) / (u + v).sqrt()
}

/// Times `run` on what `prepare` makes for the fixed secret (`true`) and for random ones.
fn test<T>(name: &str, seconds: f64, mut prepare: impl FnMut(bool, &mut Random) -> T, run: impl Fn(&T)) -> bool {
    if std::env::args().nth(2).is_some_and(|part| !name.contains(&part)) {
        return true;
    }
    let (mut random, mut times) = (Random(7), Vec::new());
    let end = Instant::now() + Duration::from_secs_f64(seconds);
    while Instant::now() < end {
        let fixed = random.bits() & 1 == 0;
        let input = prepare(fixed, &mut random);
        let start = Instant::now();
        run(black_box(&input));
        times.push((fixed, start.elapsed().as_secs_f64()));
    }
    let t = compare(&times[times.len() / 20..]); // the first ones warm the caches
    println!("{name:44}{:>9} measures   t = {t:6.2}", times.len());
    t.abs() < LIMIT
}

fn main() {
    let seconds = std::env::args().nth(1).map_or(5.0, |s| s.parse().expect("a number of seconds"));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("one thread");
    let passed = pool.install(|| {
        let shape = Shape { n: 1 << 12, depth: 3, scale_bits: 40, base_bits: 60, special: 1, special_bits: 50 };
        let c = Context::new(shape, None).expect("possible");
        let seed = |fixed: bool, r: &mut Random| {
            let mut bytes = [1; 32];
            if !fixed {
                bytes.as_chunks_mut().0.iter_mut().for_each(|b| *b = r.bits().to_le_bytes());
            }
            Seed::from_bytes(bytes)
        };
        let key = |fixed: bool, r: &mut Random| Secret::from_seed(&c, seed(fixed, r));
        let message = |fixed: bool, r: &mut Random, n: usize| -> Vec<f64> {
            (0..n).map(|_| r.value()).map(|x| if fixed { 0.0 } else { x }).collect()
        };
        let one = Secret::random(&c);

        let features = 16;
        let weights = vec![(0..features).map(|i| f64::from(i as u32) - 7.5).collect::<Vec<_>>()];
        let range = (vec![-1.0; features], vec![1.0; features]);
        let plan = Plan::new(&weights, &[0.5], &range.0, &range.1, 1e-6, Security::Bits128).expect("possible");
        let (client, server) = (plan.client(), plan.server());
        let rows = |fixed: bool, r: &mut Random| (0..32).map(|_| message(fixed, r, features)).collect::<Vec<_>>();

        [
            test(
                "vectors: encrypt, message",
                seconds,
                |f, r| message(f, r, c.slots()),
                |x| {
                    black_box(c.encrypt(&one, x));
                },
            ),
            test("vectors: encrypt, key", seconds, key, |k| {
                black_box(c.encrypt(k, &[0.5; 64]));
            }),
            test(
                "vectors: decrypt, message",
                seconds,
                |f, r| c.encrypt(&one, &message(f, r, c.slots())),
                |x| {
                    black_box(c.decrypt(&one, x));
                },
            ),
            test(
                "vectors: decrypt, key",
                seconds,
                |f, r| (key(f, r), c.encrypt(&one, &[0.5; 64])),
                |(k, x)| {
                    black_box(c.decrypt(k, x));
                },
            ),
            test("linear model: encrypt, samples", seconds, rows, |x| {
                black_box(client.encrypt(x).expect("inside the ranges"));
            }),
            test(
                "linear model: decrypt, scores",
                seconds,
                |f, r| {
                    let request = client.encrypt(&rows(f, r)).expect("inside the ranges");
                    server.run(&Request::from_bytes(&request.to_bytes()).expect("ours")).expect("ours")
                },
                |x| {
                    black_box(client.decrypt(x).expect("ours"));
                },
            ),
        ]
        .into_iter()
        .all(|ok| ok)
    });
    if !passed {
        println!("the time of an operation depends on a secret");
        std::process::exit(1);
    }
}
