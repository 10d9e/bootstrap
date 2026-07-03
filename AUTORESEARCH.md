# Autoresearch rules — bootstrap

## The problem

Implement the **fastest** TFHE programmable bootstrap that is **≥128-bit secure**. A
bootstrap takes a noisy LWE ciphertext of a message `m` and a LUT `f`, and returns a fresh
LWE ciphertext of `f(m)` with reduced noise, over `q = 2^64`.

Unlike a fixed-parameter benchmark, **you choose the parameters.** Any `n`, `k`, `N`,
decomposition, and noise are allowed as long as they clear the security gate and bootstrap
correctly.

## What you may change

**Only `src/algorithm/**`.** Everything else is frozen: the LWE encode/decode, the
secret/encryption oracle, the security estimator, the fixtures, and the scoring. The
boundary is enforced by `scripts/guard.sh` (and CI).

## The contract (do not change these signatures)

```rust
pub struct ServerKey;
pub fn params() -> Params;                         // your parameter choice
pub fn keygen(sk: &SecretKey, seed: u64) -> ServerKey;   // untimed
pub fn bootstrap(sk: &ServerKey, ct: &Lwe, lut: &Lut) -> Lwe;   // timed
```

`params()` declares your parameter set. `keygen` builds the public bootstrap material
(picking its own internal GLWE key) and is **not** timed. `bootstrap` is the **timed**
operation.

## Gates (all must pass, or the candidate is INVALID)

1. **Functional spec** — `params().message_bits == 2` — a **boolean gate bootstrap** (1 padding + 1 message bit,
   2 messages), the rs-tfhe / CGGI gate setting. You can't change the message space to game the score.
2. **Security ≥128 bits** — both the input/output LWE (dimension `n`) and the GLWE
   (dimension `k·N`) must reach **≥128-bit** security at `q = 2^64` with binary secret keys,
   per the built-in estimator (`src/harness/security.rs`).
3. **Correctness** — every fixture (each message under several LUTs, including non-identity
   ones a pass-through could not satisfy) decodes to `f(message)`, and the output-noise σ
   gives a decryption-failure margin `log2(gap/σ) ≥ 3.5` bits (≈ 2⁻⁶⁰ failure — a genuine,
   noise-reducing refresh). `cargo test --release` checks this on off-corpus inputs.

## The security estimator

`src/harness/security.rs` is a self-contained Rust approximation of the
[lattice-estimator](https://github.com/malb/lattice-estimator): the **primal-uSVP** attack,
minimized over BKZ block size and samples, with the secret rescaled to the error scale (so
binary secrets are accounted for), costed with the **standard model** —
`log2(cost) = 0.292·β + 16.4 + log2(8·d)` (BDGL16 sieving per SVP call × the number of calls
across BKZ tours). This is the model behind the "128-bit" parameters of TFHE-rs / rs-tfhe and
the homomorphicencryption.org standard (raw core-SVP `0.292β` alone is far more
conservative). Calibration: Kyber512 → ~144 bits (its NIST-level-1 gate-count figure ≈ 143);
a σ=64 toy set is far below 128. For final sign-off, cross-check with the actual estimator.

To raise security: increase the dimension (`n`, or `k·N`) and/or the noise (`lwe_sigma`,
`glwe_sigma`). Larger noise must still bootstrap correctly — the input noise is rounded away
by the mod-switch, but the key-switch / bootstrap-key noise lands in the output, so there is
a window between the security floor and the message gap.

## Score

**SCORE = deterministic wasm gas for one `bootstrap`, lower is better.** The crate is
compiled to `wasm32-unknown-unknown` with `+simd128` on the pinned toolchain and one
bootstrap is metered under wasmtime fuel (≈ one unit per executed instruction) —
`scripts/gas.sh` locally, the same in CI. Gas is bit-for-bit reproducible: local and CI
scores agree exactly, so any strict improvement is submittable. `keygen`, the correctness
fixtures and the (in-VM, deterministic) noise-margin gate are unmetered. The scored code
path is single-threaded wasm: arch-specific intrinsics (`NEON`/`AVX2`) do not run in it —
the vector ISA of the benchmark is `core::arch::wasm32` simd128.

## Ideas

- Hand-written wasm simd128 kernels (`core::arch::wasm32`) for the FFT, the pointwise
  MAC, the decomposition — the scored build vectorizes only what simd128 expresses.
- An exact NTT if it costs less gas than the f64 transform.
- Find a *cheaper* secure parameter corner: smaller `n` with larger `lwe_sigma`, a different
  `(k, N)` split, fewer decomposition levels — anything that clears the gate and bootstraps.
- Deeper register/buffer tiling, batched transforms, parallel CMux.
