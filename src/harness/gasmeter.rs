//! Gas-meter host — deterministic scoring. FROZEN — do not edit as part of autoresearch.
//!
//! Loads the crate's own wasm build (the *gas guest*, see [`super::gas`]) under wasmtime
//! with fuel metering and charges fuel for exactly one `bootstrap` call:
//!
//! ```text
//! SCORE = wasm fuel (≈ executed instructions) for one programmable bootstrap
//! ```
//!
//! Fuel is exact: the same guest bytes consume the same fuel on every machine, so —
//! unlike wall-clock — the SCORE is bit-for-bit reproducible locally and in CI. The
//! toolchain is pinned (`rust-toolchain.toml`) and the guest is always built with
//! `+simd128` (`.cargo/config.toml`), so "the guest bytes" are pinned too.
//!
//! Gates mirror the wall-clock harness, with the noise checks now *inside* the VM
//! (wasm f64 is exact IEEE-754, so even the margin is deterministic): (1) required
//! `message_bits`; (2) ≥128-bit security of the declared parameters (read back from the
//! guest, not assumed); (3a) all correctness fixtures decode; (3b) decryption-failure
//! margin ≥ 3.5 bits; (3c) the metered bootstrap itself decodes correctly. `setup`
//! (keygen) and the gate calls are unmetered — only `run_timed` pays fuel, after one
//! warm-up call to flush lazy initialization.

use wasmtime::{Config, Engine, Instance, Module, Store, TypedFunc};

use crate::harness::eval::{MARGIN_MIN_BITS, NOISE_SAMPLES};
use crate::harness::params::{
    failure_margin_bits, security_bits, Params, REQUIRED_MESSAGE_BITS, SECURITY_BITS_REQUIRED,
};

/// Meter the guest at `wasm_path`; print the gate results and `SCORE:` line.
/// Returns the process exit code (0 valid, 1 invalid/error).
pub fn run(wasm_path: &str) -> i32 {
    match run_inner(wasm_path) {
        Ok(code) => code,
        Err(e) => {
            println!("SCORE: INVALID (gas meter error: {e:#})");
            1
        }
    }
}

fn run_inner(wasm_path: &str) -> wasmtime::Result<i32> {
    let mut cfg = Config::new();
    cfg.consume_fuel(true);
    let engine = Engine::new(&cfg)?;
    let module = Module::from_file(&engine, wasm_path)?;
    let mut store = Store::new(&engine, ());
    store.set_fuel(u64::MAX / 2)?;
    let instance = Instance::new(&mut store, &module, &[])?;

    let param: TypedFunc<u32, f64> = instance.get_typed_func(&mut store, "param")?;
    let setup: TypedFunc<(), ()> = instance.get_typed_func(&mut store, "setup")?;
    let fixture_failures: TypedFunc<(), u64> =
        instance.get_typed_func(&mut store, "fixture_failures")?;
    let noise_sumsq: TypedFunc<u64, f64> = instance.get_typed_func(&mut store, "noise_sumsq")?;
    let run_timed: TypedFunc<(), u64> = instance.get_typed_func(&mut store, "run_timed")?;
    let timed_result: TypedFunc<(), u64> = instance.get_typed_func(&mut store, "timed_result")?;
    let timing_expected: TypedFunc<(), u64> =
        instance.get_typed_func(&mut store, "timing_expected")?;

    // Declared parameters, read back from the guest itself.
    let mut g = |i: u32| -> wasmtime::Result<f64> { param.call(&mut store, i) };
    let p = Params {
        n: g(0)? as usize,
        k: g(1)? as usize,
        poly: g(2)? as usize,
        message_bits: g(3)? as u32,
        lwe_sigma: g(4)?,
        glwe_sigma: g(5)?,
        // decomposition fields are internal to the guest; irrelevant to the gates below
        pbs_l: 0,
        pbs_baselog: 0,
        ks_l: 0,
        ks_baselog: 0,
    };

    // (1) functional spec.
    if p.message_bits != REQUIRED_MESSAGE_BITS {
        println!(
            "SCORE: INVALID (message_bits = {}, must be {})",
            p.message_bits, REQUIRED_MESSAGE_BITS
        );
        return Ok(1);
    }

    // (2) security gate.
    let (lwe_bits, glwe_bits) = security_bits(&p);
    println!(
        "params: n={} k={} N={} | LWE σ=2^{:.1} dim {} → {:.1} bits | GLWE σ=2^{:.1} dim {} → {:.1} bits",
        p.n, p.k, p.poly,
        p.lwe_sigma.log2(), p.n, lwe_bits,
        p.glwe_sigma.log2(), p.k * p.poly, glwe_bits,
    );
    if lwe_bits < SECURITY_BITS_REQUIRED || glwe_bits < SECURITY_BITS_REQUIRED {
        println!(
            "SCORE: INVALID (security {:.1}/{:.1} bits < {} required)",
            lwe_bits, glwe_bits, SECURITY_BITS_REQUIRED
        );
        return Ok(1);
    }
    println!("security gate: OK (≥{} bits, standard model)", SECURITY_BITS_REQUIRED);

    // (unmetered) keygen + timing input.
    setup.call(&mut store, ())?;

    // (3a) correctness fixtures, inside the VM.
    let failures = fixture_failures.call(&mut store, ())?;
    if failures != 0 {
        println!("correctness fixtures: {failures} FAILED");
        println!("\nSCORE: INVALID (a fixture decoded incorrectly)");
        return Ok(1);
    }
    println!("correctness fixtures: OK (all pass, in-VM)");

    // (3b) noise / refresh gate — deterministic in wasm.
    let sumsq = noise_sumsq.call(&mut store, NOISE_SAMPLES as u64)?;
    let sigma = (sumsq / NOISE_SAMPLES as f64).sqrt().max(1.0);
    let margin = failure_margin_bits(p, sigma);
    println!(
        "output noise: σ=2^{:.1}, failure margin {:.1} bits (need ≥{})",
        sigma.log2(),
        margin,
        MARGIN_MIN_BITS
    );
    if margin < MARGIN_MIN_BITS {
        println!("\nSCORE: INVALID (noise margin {:.1} < {} bits)", margin, MARGIN_MIN_BITS);
        return Ok(1);
    }

    // Metered score: one warm-up (flushes lazy init), then fuel for ONE bootstrap.
    run_timed.call(&mut store, ())?;
    let before = store.get_fuel()?;
    run_timed.call(&mut store, ())?;
    let gas = before - store.get_fuel()?;

    // (3c) the metered call must be a real, correct bootstrap.
    let got = timed_result.call(&mut store, ())?;
    let want = timing_expected.call(&mut store, ())?;
    if got != want {
        println!("\nSCORE: INVALID (timed bootstrap decoded {got}, want {want})");
        return Ok(1);
    }
    println!("timed bootstrap decode: OK ({got})");

    println!("\nSCORE: {gas} gas/bootstrap  (wasm fuel, deterministic) — LOWER IS BETTER");
    println!("       = {:.3} Ggas", gas as f64 / 1e9);
    Ok(0)
}
