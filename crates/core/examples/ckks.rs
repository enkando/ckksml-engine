//! Times of the operations on ciphertexts, for a shallow, a medium and a deep computation.

use std::hint::black_box;
use std::time::Instant;

use ckksml_engine::ckks::{Chain, Context, EvaluationKeys, Secret, Weight};
use ckksml_engine::security::Security;

fn time<T>(name: &str, mut f: impl FnMut() -> T) {
    let mut best = f64::INFINITY;
    let begin = Instant::now();
    for _ in 0..200 {
        let start = Instant::now();
        black_box(f());
        best = best.min(start.elapsed().as_secs_f64());
        if begin.elapsed().as_secs_f64() > 1.0 {
            break;
        }
    }
    println!("  {name:<28} {:>9.3} ms", best * 1e3);
}

fn main() {
    let rings: Vec<usize> = (12..=17).map(|k| 1 << k).collect();
    for (depth, scale_bits) in [(3, 40), (7, 45), (18, 40)] {
        let chain = Chain::choose(&rings, depth, scale_bits, 60, Some(Security::Bits128)).expect("secure parameters");
        println!(
            "depth {depth}: n = 2^{}, {} + {} primes, {} digits, {} bits",
            chain.shape.n.trailing_zeros(),
            chain.primes.len(),
            chain.special.len(),
            chain.digits.len(),
            chain.modulus_bits()
        );
        let c = Context::new(chain.shape, Some(Security::Bits128)).expect("the chain is secure");
        let s = Secret::random(&c);
        let keys = EvaluationKeys::new(&c, &s, &c.steps(&[1]));
        let v: Vec<f64> = (0..c.slots()).map(|i| (i as f64).sin()).collect();
        let (x, y) = (c.encrypt(&s, &v), c.encrypt(&s, &v));
        time("encrypt", || c.encrypt(&s, &v));
        time("decrypt", || c.decrypt(&s, &x));
        time("encode", || c.encode(&v, depth));
        time("add", || c.add(&x, &y));
        time("number * x", || c.weighted_sum(&[(&x, Weight::Number(0.3))], depth));
        time("x * y", || c.sum_of_products(&keys, &[(&x, &y)]));
        let terms: Vec<_> = (0..30).map(|_| (&x, &y)).collect();
        time("sum of 30 products", || c.sum_of_products(&keys, &terms));
        time("rotate", || c.rotate(&keys, &x, 1));
    }
}
