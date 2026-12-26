//! Time of each step for a linear model with 30 features and one output.
//!
//! cargo run --release --example linear

use std::time::Instant;

use ckksml_engine::linear::Plan;
use ckksml_engine::security::Security;

fn main() {
    let features = 30;
    let weights = vec![(0..features).map(|f| f64::from(f).sin()).collect()];
    let (lower, upper) = (vec![-4.0; features as usize], vec![4.0; features as usize]);
    for precision in [1e-2, 1e-6] {
        let plan = Plan::new(&weights, &[0.3], &lower, &upper, precision, Security::Bits128).expect("a valid model");
        println!("precision {precision:e}: n = {}, {} bits", plan.ring_size(), plan.modulus_bits());
        let (client, server) = (plan.client(), plan.server());
        for samples in [1, 256, 4096] {
            let x: Vec<Vec<f64>> =
                (0..samples).map(|s| (0..features).map(|f| f64::from(s * 31 + f * 7).cos()).collect()).collect();
            let mut best = [f64::INFINITY; 3];
            for _ in 0..20 {
                let start = Instant::now();
                let request = client.encrypt(&x).expect("valid samples");
                best[0] = best[0].min(start.elapsed().as_secs_f64());
                let start = Instant::now();
                let response = server.run(&request).expect("a valid request");
                best[1] = best[1].min(start.elapsed().as_secs_f64());
                let start = Instant::now();
                client.decrypt(&response).expect("a valid response");
                best[2] = best[2].min(start.elapsed().as_secs_f64());
            }
            let [encrypt, run, decrypt] = best.map(|t| t * 1e3);
            println!("  {samples:>4} samples: encrypt {encrypt:.3} ms, server {run:.3} ms, decrypt {decrypt:.3} ms");
        }
    }
}
