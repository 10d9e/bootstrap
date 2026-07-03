//! Gas-guest exports — the wasm side of deterministic scoring. FROZEN — do not edit as
//! part of autoresearch.
//!
//! This module is compiled only for `wasm32`: the crate builds as a `cdylib` whose exports
//! are driven by the native metering host ([`super::gasmeter`], `bootstrap gas`). The host
//! charges wasmtime **fuel** (one unit per executed wasm instruction) for exactly one
//! [`bootstrap`] call — everything else (keygen, correctness fixtures, the noise-margin
//! sample) runs unmetered, mirroring the old wall-clock harness where only `bootstrap` was
//! timed. Fuel is exact and reproducible: the same guest bytes consume the same fuel on
//! every machine, so the SCORE is bit-for-bit deterministic.
//!
//! Guest/host protocol (all exports `extern "C"`):
//!   `param(i)`            parameter fields, so the host gates security/spec without
//!                         assuming its own `params()` matches the guest's
//!   `setup()`             keygen + timing input (unmetered)
//!   `fixture_failures()`  correctness fixtures, returns #failures (unmetered)
//!   `noise_sumsq(n)`      Σ e² over `n` fresh bootstraps (unmetered; margin gate)
//!   `run_timed()`         ONE bootstrap of the timing fixture — the metered call
//!   `timed_result()`      decrypt of the last `run_timed` output (unmetered check)
//!   `timing_expected()`   `lut[TIMING_MESSAGE]` (what `timed_result` must equal)

use std::sync::Mutex;

use crate::algorithm::{bootstrap, keygen, params, ServerKey};
use crate::harness::eval::{KEYGEN_SEED, SECRET_SEED};
use crate::harness::fixtures;
use crate::harness::params::{
    decrypt, encrypt, gen_secret_key, output_noise_signed, Lwe, SecretKey,
};

struct State {
    sk: SecretKey,
    server: ServerKey,
    timing_ct: Lwe,
    timed_out: Option<Lwe>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Parameter fields by index (as f64 — exact for every field we ship): 0 n, 1 k, 2 poly,
/// 3 message_bits, 4 lwe_sigma, 5 glwe_sigma.
#[no_mangle]
pub extern "C" fn param(i: u32) -> f64 {
    let p = params();
    match i {
        0 => p.n as f64,
        1 => p.k as f64,
        2 => p.poly as f64,
        3 => p.message_bits as f64,
        4 => p.lwe_sigma,
        5 => p.glwe_sigma,
        _ => f64::NAN,
    }
}

/// Build the secret key, server key and timing input (unmetered, "keygen is free").
#[no_mangle]
pub extern "C" fn setup() {
    let p = params();
    let sk = gen_secret_key(p, SECRET_SEED);
    let server = keygen(&sk, KEYGEN_SEED);
    let timing_ct = encrypt(p, &sk, fixtures::TIMING_MESSAGE, fixtures::TIMING_SEED);
    *STATE.lock().unwrap() = Some(State {
        sk,
        server,
        timing_ct,
        timed_out: None,
    });
}

/// Run every correctness fixture; return the number of failures (0 = gate passes).
#[no_mangle]
pub extern "C" fn fixture_failures() -> u64 {
    let p = params();
    let guard = STATE.lock().unwrap();
    let st = guard.as_ref().unwrap();
    let mut failures = 0u64;
    for fx in fixtures::all() {
        let ct = encrypt(p, &st.sk, fx.message, fx.seed);
        let out = bootstrap(&st.server, &ct, &fx.lut);
        if decrypt(p, &st.sk, &out) != fx.lut.values[fx.message as usize] {
            failures += 1;
        }
    }
    failures
}

/// Σ e² of the signed output noise over `n` fresh bootstraps of the timing message
/// (seeds `0xA50_000 + i`, matching the wall-clock harness). The host derives σ and the
/// decryption-failure margin. Deterministic: wasm f64 arithmetic is exact IEEE-754.
#[no_mangle]
pub extern "C" fn noise_sumsq(n: u64) -> f64 {
    let p = params();
    let guard = STATE.lock().unwrap();
    let st = guard.as_ref().unwrap();
    let lut = fixtures::timing_lut();
    let expected = lut.values[fixtures::TIMING_MESSAGE as usize];
    let mut sumsq = 0.0f64;
    for i in 0..n {
        let ct = encrypt(p, &st.sk, fixtures::TIMING_MESSAGE, 0xA50_000 + i);
        let out = bootstrap(&st.server, &ct, &lut);
        let e = output_noise_signed(p, &st.sk, &out, expected) as f64;
        sumsq += e * e;
    }
    sumsq
}

/// ONE programmable bootstrap of the timing fixture — the call the host meters. The output
/// is stashed for [`timed_result`] and its body returned so the work cannot be elided.
#[no_mangle]
pub extern "C" fn run_timed() -> u64 {
    let mut guard = STATE.lock().unwrap();
    let st = guard.as_mut().unwrap();
    let lut = fixtures::timing_lut();
    let out = bootstrap(&st.server, &st.timing_ct, &lut);
    let b = out.b;
    st.timed_out = Some(out);
    b
}

/// Decrypt of the last [`run_timed`] output (unmetered) — the host requires this to equal
/// [`timing_expected`], so the metered call must be a real, correct bootstrap.
#[no_mangle]
pub extern "C" fn timed_result() -> u64 {
    let p = params();
    let guard = STATE.lock().unwrap();
    let st = guard.as_ref().unwrap();
    decrypt(p, &st.sk, st.timed_out.as_ref().unwrap())
}

/// The decode the metered bootstrap must produce: `timing_lut[TIMING_MESSAGE]`.
#[no_mangle]
pub extern "C" fn timing_expected() -> u64 {
    fixtures::timing_lut().values[fixtures::TIMING_MESSAGE as usize]
}
