//! Native wall-clock bench: keygen once, N bootstraps, every decode verified.
//! Reports min / median / p90 — the min is the load-robust figure of merit.
use bootstrap::harness::params::{decrypt, encrypt, gen_secret_key, output_noise_signed};
use bootstrap::harness::fixtures;
use bootstrap::harness::eval::{KEYGEN_SEED, SECRET_SEED};
use bootstrap::{bootstrap, keygen, params};
use std::time::Instant;

fn main() {
    let iters: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(40);
    let p = params();
    eprintln!("params: n={} k={} N={} b={}", p.n, p.k, p.poly, p.pbs_baselog);
    let sk = gen_secret_key(p, SECRET_SEED);
    let t0 = Instant::now();
    let server = keygen(&sk, KEYGEN_SEED);
    eprintln!("keygen: {:.1}s", t0.elapsed().as_secs_f64());
    let lut = fixtures::timing_lut();
    let ct = encrypt(p, &sk, fixtures::TIMING_MESSAGE, fixtures::TIMING_SEED);
    let expected = lut.values[fixtures::TIMING_MESSAGE as usize];

    // correctness + informal noise margin over 32 fresh bootstraps
    let mut sumsq = 0.0f64;
    let mut fails = 0u32;
    for i in 0..32u64 {
        let c = encrypt(p, &sk, fixtures::TIMING_MESSAGE, 0xA50_000 + i);
        let out = bootstrap(&server, &c, &lut);
        if decrypt(p, &sk, &out) != expected {
            fails += 1;
        }
        let e = output_noise_signed(p, &sk, &out, expected) as f64;
        sumsq += e * e;
    }
    let sigma = (sumsq / 32.0).sqrt();
    let gap = (p.delta() / 2) as f64;
    eprintln!("noise: sigma=2^{:.1}, margin {:.2} bits, decode fails {}/32", sigma.log2(), (gap / sigma).log2(), fails);

    // timing
    let mut times: Vec<u64> = Vec::with_capacity(iters);
    let mut out = bootstrap(&server, &ct, &lut); // warm
    for _ in 0..iters {
        let t = Instant::now();
        out = bootstrap(&server, &ct, &lut);
        times.push(t.elapsed().as_nanos() as u64);
        assert_eq!(decrypt(p, &sk, &out), expected, "decode failed");
    }
    times.sort_unstable();
    println!(
        "WALL: min {} ns | median {} ns | p90 {} ns  ({} iters, all decodes correct)",
        times[0], times[iters / 2], times[iters * 9 / 10], iters
    );
    std::hint::black_box(&out);
}
