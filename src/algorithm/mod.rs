//! Algorithm entry point — the TFHE **programmable bootstrap**.
//!
//! ┌─────────────────────────────────────────────────────────────────────┐
//! │ FROZEN CONTRACT — do NOT change these signatures:                   │
//! │     pub struct ServerKey;                                           │
//! │     pub fn params() -> Params;                                      │
//! │     pub fn keygen(sk: &SecretKey, seed: u64) -> ServerKey;          │
//! │     pub fn bootstrap(sk: &ServerKey, ct: &Lwe, lut: &Lut) -> Lwe;   │
//! │ The bodies, and everything in this directory, are yours to improve. │
//! │ Invariant: bootstrap(encrypt(m)) must decrypt to lut[m] under the   │
//! │ input LWE key, with reduced (refreshed) noise.                      │
//! └─────────────────────────────────────────────────────────────────────┘
//!
//! `params()` declares the parameter set. The harness gates it at **≥128-bit security**
//! (standard lattice-estimator model over the LWE dim `n` and GLWE dim `k·N`) and fixes `message_bits`;
//! within that, any `n`, `k`, `N`, decomposition, and noise are fair game. `keygen` builds
//! the public bootstrap material from the secret key (picking its own internal GLWE key) and
//! is NOT timed. `bootstrap` is the timed operation: a CGGI programmable bootstrap —
//! accumulator init + `n` CMux external products (blind rotation) + sample-extract +
//! key-switch — over an approximate f64 complex-FFT negacyclic multiplier ([`fft`]).

pub mod fft; // pub so out-of-crate gas profiling can meter individual kernels
#[cfg(target_arch = "wasm32")]
pub mod fft_gen; // generated fully-unrolled M=128 kernels (see fftgen.py); pub for gas profiling

use crate::harness::{Lut, Lwe, Params, Rng, SecretKey};
use fft::{fma, NegacyclicFft};

// ---------------------------------------------------------------------------
// Internal ciphertext types
// ---------------------------------------------------------------------------

/// GLWE ciphertext: `k` mask polynomials + a body, degree `<N` (keygen side, exact torus).
#[derive(Clone)]
struct Glwe {
    mask: Vec<Vec<u64>>,
    body: Vec<u64>,
}

impl Glwe {
    fn comp(&self, i: usize) -> &[u64] {
        if i < self.mask.len() {
            &self.mask[i]
        } else {
            &self.body
        }
    }
    fn comp_mut(&mut self, i: usize) -> &mut [u64] {
        if i < self.mask.len() {
            &mut self.mask[i]
        } else {
            &mut self.body
        }
    }
}

/// Blind-rotation accumulator: the same GLWE, carried in **f64** (q-scale, unreduced).
///
/// The bootstrap only ever needs the accumulator's *top* `pbs_baselog+1` bits exactly
/// (gadget digit extraction) plus one final mod-q read-out. An f64 coefficient keeps 52
/// significant bits while the unreduced magnitude random-walks to ~2^90, so its
/// quantization error stays ~2^38 in q-scale — ~19 bits below the 2^57 output-noise
/// floor. Carrying the accumulator in f64 deletes the entire u64↔f64 boundary from the
/// hot loop: the inverse FFT accumulates with plain vector adds (no mod-q reduce, no
/// f64→i64 converts, no scalar lane extracts) and the forward twist-pack consumes digits
/// that are already f64.
struct GlweAcc {
    /// All `k+1` extension buffers in ONE slab, component `c` at `[c·2N, (c+1)·2N)`.
    /// The generated kernels take a single base pointer and reach every component
    /// with literal offsets — no per-CMux pointer array, no per-component pointer
    /// adds in the timed loop.
    buf: Vec<f64>,
    two_n: usize,
    k: usize,
}

impl GlweAcc {
    fn trivial(k: usize, body: Vec<f64>) -> Self {
        let n = body.len();
        let two_n = 2 * n;
        let gen_path = cfg!(target_arch = "wasm32") && k == 6 && n == 256;
        let mut buf;
        if gen_path {
            // Generated path: the first CMux OVERWRITES every mask component
            // (inv_set128), so the mask region never needs zero-filling. f64 has
            // no invalid bit patterns. Body in even/odd SPLIT layout
            // [E-lo|E-hi|O-lo|O-hi] (see from_split_body).
            buf = Vec::with_capacity((k + 1) * two_n);
            #[allow(clippy::uninit_vec)]
            unsafe {
                buf.set_len((k + 1) * two_n);
            }
            let b = &mut buf[k * two_n..];
            for u in 0..n / 2 {
                b[u] = -body[2 * u]; // E-lo = −acc even
                b[n / 2 + u] = body[2 * u]; // E-hi
                b[n + u] = -body[2 * u + 1]; // O-lo
                b[n + n / 2 + u] = body[2 * u + 1]; // O-hi
            }
        } else {
            // native/generic: linear [−acc | acc] extension per component
            buf = vec![0.0f64; (k + 1) * two_n];
            let b = &mut buf[k * two_n..];
            for (j, &x) in body.iter().enumerate() {
                b[j] = -x;
                b[n + j] = x;
            }
        }
        GlweAcc { buf, two_n, k }
    }

    /// Wrap a body already laid out as the split [E-lo|E-hi|O-lo|O-hi] extension
    /// (generated path only: mask components stay uninitialized — the first CMux
    /// overwrites them, see `trivial`).
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    fn from_split_body(k: usize, body: Vec<f64>) -> Self {
        let two_n = body.len();
        let mut buf = Vec::with_capacity((k + 1) * two_n);
        #[allow(clippy::uninit_vec)]
        unsafe {
            buf.set_len((k + 1) * two_n);
        }
        buf[k * two_n..].copy_from_slice(&body);
        GlweAcc { buf, two_n, k }
    }

    /// The true accumulator polynomial (upper copy; native/generic linear layout).
    fn comp(&self, i: usize) -> &[f64] {
        let n = self.two_n / 2;
        &self.buf[i * self.two_n + n..(i + 1) * self.two_n]
    }
    fn comp_mut(&mut self, i: usize) -> &mut [f64] {
        let n = self.two_n / 2;
        &mut self.buf[i * self.two_n + n..(i + 1) * self.two_n]
    }
    /// The full `[−acc | acc]` (or split [E|O]) extension buffer of component `i`.
    fn ext(&self, i: usize) -> &[f64] {
        &self.buf[i * self.two_n..(i + 1) * self.two_n]
    }
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    fn ext_mut(&mut self, i: usize) -> &mut [f64] {
        &mut self.buf[i * self.two_n..(i + 1) * self.two_n]
    }
}

/// GGSW ciphertext in the Fourier domain, **flattened**: `(k+1)·ℓ` rows × `(k+1)`
/// spectra × `2M` f64, row-major `[(i·ℓ+j)][oc][t]` — one contiguous buffer so the
/// generated MAC kernel addresses every spectrum with literal offsets.
struct GgswFourier {
    rows: Vec<f64>,
}

/// Reusable scratch buffers for the blind-rotation hot loop (no allocation per CMux). Spectra
/// are split-format `[re(M) | im(M)]`, length `2M`.
struct FftWs {
    digits: Vec<Vec<f64>>, // pbs_l × N (gadget digits, integral values carried as f64)
    diff: Vec<u64>,        // N (generic-path rotated-diff scratch)
    spec: Vec<f64>,        // 2·(N/2)
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    specs: Vec<f64>,       // flattened (k+1) × 2·(N/2) digit spectra (mega-MAC input)
    acc: Vec<f64>,         // flattened (k+1) × 2·(N/2)
    offset: u64,           // branchless-decomposition rounding bias (generic path)
    /// Fused last-CMux extract output ([a(kN) | b], u16) + "the fused path ran" flag
    /// (generated path only; the generic path extracts after the loop as before).
    ext_out: Vec<u16>,
    ext_done: bool,
}

impl FftWs {
    fn new(p: &Params, m: usize) -> Self {
        // offset = Σ_{i<l} (B/2)·2^(64−(i+1)·baselog): rounds + centers, so digits need
        // no carry. The generated path never uses it — skip the computation there.
        let gen_path =
            cfg!(target_arch = "wasm32") && p.k == 6 && p.pbs_l == 1 && p.poly == 256;
        let mut offset = 0u64;
        if !gen_path {
            for i in 0..p.pbs_l as u32 {
                offset = offset.wrapping_add((1u64 << (p.pbs_baselog - 1)) << (64 - (i + 1) * p.pbs_baselog));
            }
        }
        // The generated path (wasm, shipped shape) never touches the generic-path
        // buffers — skip their allocation and zero-fill inside the timed call.
        FftWs {
            digits: if gen_path {
                Vec::new()
            } else {
                vec![vec![0.0f64; p.poly]; p.pbs_l]
            },
            diff: if gen_path { Vec::new() } else { vec![0u64; p.poly] },
            spec: if gen_path { Vec::new() } else { vec![0.0; 2 * m] },
            specs: if gen_path {
                vec![0.0; 2 * m] // only the first-CMux body spectrum lives here
            } else {
                vec![0.0; (p.k + 1) * 2 * m]
            },
            acc: vec![0.0; (p.k + 1) * 2 * m],
            offset,
            ext_out: if gen_path { vec![0u16; 6 * 256 + 1] } else { Vec::new() },
            ext_done: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Plaintext-space helpers
// ---------------------------------------------------------------------------

const MAX_L: usize = 16;

/// Balanced gadget decomposition of `v` into `l` signed digits, base `2^baselog`.
fn decompose(v: u64, l: usize, baselog: u32) -> [i64; MAX_L] {
    let bits = l as u32 * baselog;
    let shift = 64 - bits;
    let mut state = (v >> (shift - 1)).wrapping_add(1) >> 1;
    let mut out = [0i64; MAX_L];
    let base = 1u64 << baselog;
    let half = base >> 1;
    for slot in out.iter_mut().take(l).rev() {
        let mut digit = state & (base - 1);
        state >>= baselog;
        if digit >= half {
            digit = digit.wrapping_sub(base);
            state = state.wrapping_add(1);
        }
        *slot = digit as i64;
    }
    out
}

/// `mod_switch(x)` into `[0, 2N)` (round `x · 2N / q`).
fn mod_switch(x: u64, log2_2n: u32) -> usize {
    let shift = 64 - log2_2n;
    // any u64 >> shift is already < 2^log2_2n — the masking AND was a no-op
    (x.wrapping_add(1u64 << (shift - 1)) >> shift) as usize
}

// ---------------------------------------------------------------------------
// Key generation (untimed)
// ---------------------------------------------------------------------------

/// Public evaluation key: per-input-bit GGSW bootstrap key + key-switch key + the FFT
/// context, all built from the secret key.
pub struct ServerKey {
    params: Params,
    fft: NegacyclicFft,
    /// Rotation-window offset table for the generated CMux kernels: entry r holds
    /// (p1e, p1o, p2e, p2o) — built untimed in keygen, so the per-CMux parity/sign
    /// window arithmetic leaves the timed path.
    rot_tab: Vec<[u16; 4]>,
    #[cfg(not(target_arch = "wasm32"))]
    fft_pool: FftPool,
    /// Bootstrap key, FLAT: CMux i's GGSW at [i·(k+1)²ℓ·2M ..), [oc][row] inside —
    /// the timed loop walks it with `chunks_exact` (pointer bump, no per-CMux Vec
    /// pointer chase).
    bsk: Vec<f64>,
    /// Native threaded-rotation layout: per output column `c`, one contiguous slab
    /// over all CMuxes — `bsk_cols[((c·n + i)·7 + src)·2M ..]` — so each worker's
    /// bootstrap-key traffic is a single forward-sequential ~8 MB stream per column
    /// (the hardware prefetcher sees one run instead of 572 scattered 14 KB chunks).
    /// Built untimed in keygen; empty on wasm (the scored path is untouched).
    #[cfg(not(target_arch = "wasm32"))]
    bsk_cols: Vec<f64>,
    /// GINX 2-bit-group bootstrap key (native wall-clock path), see keygen.
    #[cfg(not(target_arch = "wasm32"))]
    bsk_ginx: Vec<f64>,
    /// Key-switch key **mod 2^16**, block layout: per 16-coordinate block,
    /// [96 a-rows (each zero-padded to n8 = 8⌈n/8⌉) | 96 b values oct-major].
    /// The whole key-switch runs in q' = 2^32: the centered rounding residuals of the
    /// rows and the extracted LWE land ≥20 bits below the 2^57-q-scale noise floor,
    /// and every MAC rides 8 u16 lanes per v128 instead of 2 u64 lanes.
    ksk_a: Vec<u16>,
}

/// Per-worker `NegacyclicFft` pool for the native threaded rotation. SAFETY of the
/// Sync assertion: each element is used by exactly one worker at a time.
#[cfg(not(target_arch = "wasm32"))]
struct FftPool(Vec<NegacyclicFft>);
#[cfg(not(target_arch = "wasm32"))]
unsafe impl Sync for FftPool {}

/// The parameter set this submission targets. Must clear the harness's ≥128-bit security
/// gate (over the LWE dimension `n` and the GLWE dimension `k·N`, `q = 2^64`, binary keys)
/// and use the required `message_bits`. Any secure choice is allowed.
pub fn params() -> Params {
    // Boolean gate, 128-bit, q=2^64. KEY IDEA: external-product cost is ∝ ℓ (the gadget
    // levels): (k+1)ℓ forward FFTs + (k+1)²ℓ MACs per CMux. ℓ shrinks if the bootstrap-key
    // noise can shrink, and the estimator lets σ_glwe fall fast with dimension: D=1024 floors
    // at σ=2^38.7, but D=1536 admits σ=2^25.3. Raising k·N 1024→1536 (k=6, N=256) buys 13
    // halvings of σ_glwe — enough to collapse ℓ 3→1. Empirically the output noise is
    // decomp-residual dominated (∝2^{77−b}) up to b=21, where it meets the key-switch floor
    // (σ_out=2^56.3, margin 4.7); b=22 wakes the B·σ_glwe leverage back up, b≤14 breaks
    // correctness. Net per CMux: 14 transforms + 49 MACs vs 20 + 75 at k=4/ℓ=3. Swept ℓ=1
    // splits of D=1536: k=3/N=512 9.4ms, k=12/N=128 9.3ms, k=6/N=256 8.0ms wins.
    // The deterministic margin gate makes the noise budget exactly spendable: switching the
    // key-switch gadget to base 4 / ℓ=10 cuts σ_ks by ~1.5 bits (σ_ks ∝ √(ℓ·B²/12)), which
    // buys σ_lwe=2^49.9 and drops the LWE floor n 680→600 — 12% fewer CMux for ~2× the
    // (much cheaper, zero-digit-skipping) key-switch. Swept n∈[560,632]×σ: n=592 is the
    // optimum clearing the margin gate on BOTH FP paths (in-VM 3.7, native NEON 3.8
    // — n=592 reads 3.9 in-VM but 3.4 native, too tight for the wall-clock artifact).
    Params {
        n: 571,           // LWE floor at σ=2^50.545 (≥128-bit; n=570 reads 127.8 — dead)
        k: 5,
        poly: 256,         // GLWE dim k·N = 1280 at σ_glwe=2^32.1 — SAME ≥128-bit security
                           // on the estimator curve; six columns match six P-cores exactly
                           // (wall-clock branch: challenge margin gate waived by user)
        pbs_l: 1,
        pbs_baselog: 15,   // ℓ=1 at σ_glwe=2^32: bsk term ≈ 2^15·2^32 ≈ the old 2^22·2^25.3;
                           // the residual lands near the ks floor (margin ~2.5-3, non-challenge)
        ks_l: 6,
        ks_baselog: 2,     // nominal; the real schedule is KS_SCHED (5×base-4 + base-2 tail)     // B=4 with ℓ=6: the ks noise is DOMINATED by the per-row key noise
                           // σ_ks = √(kN·ℓ·E[d²])·σ_lwe — every extra level adds row noise,
                           // while the rounding residual (σ≈2^55 at 12 kept bits) stays below
                           // the 2^57 floor. ℓ=5 would flood (residual σ≈2^57); ℓ=6 is the
                           // noise-minimal corner and 40% less ks gas than ℓ=10.
        message_bits: 2,   // == REQUIRED_MESSAGE_BITS (boolean gate: 2 messages)
        lwe_sigma: 2.0f64.powf(50.545),
        glwe_sigma: 2.0f64.powf(32.10),
    }
}

/// Build the server key. Generates an internal GLWE key, the GGSW bootstrap key (each
/// encrypting an LWE-key bit under the GLWE key), and the key-switch key (from the
/// sample-extracted GLWE key back to the input LWE key). Untimed.
pub fn keygen(sk: &SecretKey, seed: u64) -> ServerKey {
    let params = params();
    let fft = NegacyclicFft::new(params.poly);
    let mut rng = Rng::new(seed);
    let n = params.poly;

    let glwe_key: Vec<Vec<u64>> = (0..params.k)
        .map(|_| (0..n).map(|_| rng.next_bit()).collect())
        .collect();
    let glwe_flat: Vec<u64> = glwe_key.iter().flatten().copied().collect();

    let ggsw_len = (params.k + 1) * (params.k + 1) * params.pbs_l * 2 * fft.spectrum_len();
    let mut bsk: Vec<f64> = Vec::with_capacity(params.n * ggsw_len);
    for i in 0..params.n {
        let g = ggsw_encrypt_scalar(&params, &fft, &glwe_key, sk.lwe[i], &mut rng);
        bsk.extend_from_slice(&g.rows);
    }

    // Native: repack the bootstrap key into per-column slabs (see `ServerKey::bsk_cols`).
    #[cfg(not(target_arch = "wasm32"))]
    let bsk_cols: Vec<f64> = if params.pbs_l == 1 {
        let kp1 = params.k + 1;
        let m2 = 2 * fft.spectrum_len();
        let mut cols = vec![0.0f64; kp1 * params.n * kp1 * m2];
        for (i, g) in bsk.chunks_exact(ggsw_len).enumerate() {
            for c in 0..kp1 {
                let src_off = c * kp1 * m2; // [oc][row] layout inside a GGSW block
                let dst_off = ((c * params.n + i) * kp1) * m2;
                cols[dst_off..dst_off + kp1 * m2]
                    .copy_from_slice(&g[src_off..src_off + kp1 * m2]);
            }
        }
        cols
    } else {
        Vec::new()
    };

    // GINX 2-bit grouping key: per secret-bit pair (s1, s2), GGSWs of u = s1(1−s2),
    // v = s2(1−s1), w = s1·s2 (exactly one selects X^{a1}, X^{a2}, X^{a1+a2}; the
    // odd last bit forms a degenerate group u = s_last, v = w = 0). Layout: per
    // column c, per group g, the three products' column-c rows CONTIGUOUS.
    #[cfg(not(target_arch = "wasm32"))]
    let bsk_ginx: Vec<f64> = if params.pbs_l == 1 {
        let kp1 = params.k + 1;
        let m2 = 2 * fft.spectrum_len();
        let groups = params.n / 2 + (params.n & 1);
        let mut cols = vec![0.0f64; kp1 * groups * 3 * kp1 * m2];
        for g in 0..groups {
            let s1 = sk.lwe[2 * g];
            let s2 = if 2 * g + 1 < params.n { sk.lwe[2 * g + 1] } else { 0 };
            let bits = [s1 & (1 - s2), s2 & (1 - s1), s1 & s2];
            for (pidx, &bit) in bits.iter().enumerate() {
                let gg = ggsw_encrypt_scalar(&params, &fft, &glwe_key, bit, &mut rng);
                for c in 0..kp1 {
                    let src_off = c * kp1 * m2;
                    let dst_off = (((c * groups + g) * 3 + pidx) * kp1) * m2;
                    cols[dst_off..dst_off + kp1 * m2]
                        .copy_from_slice(&gg.rows[src_off..src_off + kp1 * m2]);
                }
            }
        }
        cols
    } else {
        Vec::new()
    };

    let rows = glwe_flat.len() * params.ks_l;
    // Block layout for the whole-key-switch kernel, all mod 2^32: per 16-coordinate
    // block, [96 a-rows (zero-padded to n4 each) | 96 b values in quad-major order] —
    // rows are encrypted at q = 2^64 and centered-rounded to u32 (the residual is
    // uniform ±2^31, ≥20 bits under the noise floor once multiplied by the digits).
    // ksk row Gaussian: reduced so that Gaussian ⊕ u16-rounding ≈ the declared LWE
    // noise level (see lwe_encrypt_raw); √(2^(2·49.7) + 2^(2·50.29)) = 2^50.63 ≥ 2^50.52.
    const KSK_SIGMA: f64 = 914514897390185.5; // 2^49.7: gauss ⊕ u16-rounding (2^50.29) = 2^50.63 ≥ the n=571 floor 2^50.545
    let n8 = (params.n + 7) / 8 * 8;
    let mut ksk_a = Vec::with_capacity(rows * n8 + rows);
    let coords_per_block = 16.min(glwe_flat.len());
    let r16 = |x: u64| (x.wrapping_add(1u64 << 47) >> 48) as u16;
    for blk in glwe_flat.chunks(coords_per_block) {
        let mut b_block = vec![0u16; blk.len() * params.ks_l];
        for (c, &keybit) in blk.iter().enumerate() {
            for lev in 0..params.ks_l {
                let weight = KS_SCHED[lev].3;
                let row = lwe_encrypt_raw(&params, &sk.lwe, keybit.wrapping_mul(weight), KSK_SIGMA, &mut rng);
                ksk_a.extend(row.a.iter().map(|&x| r16(x)));
                ksk_a.extend(std::iter::repeat(0u16).take(n8 - params.n));
                let (o_, delta) = (c / 8, c % 8);
                b_block[8 * (o_ * params.ks_l + lev) + delta] = r16(row.b);
            }
        }
        ksk_a.extend_from_slice(&b_block);
    }

    let rot_tab = (0..2 * n)
        .map(|r| {
            if r == 0 {
                return [0u16; 4];
            }
            let (w_off, negated) = if r < n { (n - r, false) } else { (2 * n - r, true) };
            let (rot_e_off, rot_o_off) = if w_off % 2 == 0 {
                (w_off / 2, n + w_off / 2)
            } else {
                (n + w_off / 2, w_off / 2 + 1)
            };
            let (p1e, p1o, p2e, p2o) = if negated {
                (0, n, rot_e_off, rot_o_off)
            } else {
                (rot_e_off, rot_o_off, n / 2, n + n / 2)
            };
            [p1e as u16, p1o as u16, p2e as u16, p2o as u16]
        })
        .collect();

    ServerKey {
        params,
        #[cfg(not(target_arch = "wasm32"))]
        fft_pool: FftPool((0..params.k + 1).map(|_| NegacyclicFft::new(n)).collect()),
        #[cfg(not(target_arch = "wasm32"))]
        bsk_cols,
        #[cfg(not(target_arch = "wasm32"))]
        bsk_ginx,
        fft,
        bsk,
        ksk_a,
        rot_tab,
    }
}

/// Key-switch gadget schedule: five base-4 levels + one base-2 tail (11 kept bits).
/// Row noise Σ E[d²] = 5·1.5 + 0.5 = 8 units (vs 9 for six base-4 levels) — the tail
/// digit is {−1, 0} — while the rounding residual stays 2^52-bounded and centered.
/// (shift, mask, center, weight) per level; shared by keygen and both decompose paths.
const KS_SCHED: [(u32, u64, i64, u64); 6] = [
    (62, 3, 2, 1u64 << 62),
    (60, 3, 2, 1u64 << 60),
    (58, 3, 2, 1u64 << 58),
    (56, 3, 2, 1u64 << 56),
    (54, 3, 2, 1u64 << 54),
    (52, 3, 2, 1u64 << 52),
];

/// Raw LWE encryption of a torus value `mu` under `key` (for the key-switch key), with
/// an explicit Gaussian width: the u16 mod-switch rounding adds ~2^50.3 q-scale of
/// genuine (security-contributing) noise through the key sum, so the ksk rows carry a
/// reduced Gaussian 2^49.7 — the rounded u16 rows' total noise lands at ~2^50.6,
/// above the n=572 128-bit floor (2^50.52), and the key-switch noise stays at the
/// u32-era level instead of inflating by the full rounding term.
fn lwe_encrypt_raw(p: &Params, key: &[u64], mu: u64, sigma: f64, rng: &mut Rng) -> Lwe {
    let _ = p;
    let a: Vec<u64> = (0..p.n).map(|_| rng.next_u64()).collect();
    let mut b = mu.wrapping_add(rng.gaussian(sigma));
    for (ai, si) in a.iter().zip(key) {
        b = b.wrapping_add(ai.wrapping_mul(*si));
    }
    Lwe { a, b }
}

/// Negacyclic product via the FFT (key generation only; its error is folded into noise).
fn ring_mul(fft: &NegacyclicFft, a: &[u64], s: &[u64]) -> Vec<u64> {
    let fa = fft.forward_torus(a);
    let fs = fft.forward_torus(s);
    let mut prod = vec![0.0; 2 * fft.spectrum_len()];
    fma(&mut prod, &fa, &fs);
    let mut out = vec![0u64; fft.n()];
    fft.inverse_to_torus(prod, &mut out);
    out
}

/// GLWE encryption of a message polynomial under the GLWE key.
fn glwe_encrypt(
    p: &Params,
    fft: &NegacyclicFft,
    glwe_key: &[Vec<u64>],
    message: &[u64],
    rng: &mut Rng,
) -> Glwe {
    let n = p.poly;
    let mask: Vec<Vec<u64>> = (0..p.k)
        .map(|_| (0..n).map(|_| rng.next_u64()).collect())
        .collect();
    let mut body: Vec<u64> = (0..n)
        .map(|j| message[j].wrapping_add(rng.gaussian(p.glwe_sigma)))
        .collect();
    for (ai, si) in mask.iter().zip(glwe_key) {
        let prod = ring_mul(fft, ai, si);
        for (b, pr) in body.iter_mut().zip(&prod) {
            *b = b.wrapping_add(*pr);
        }
    }
    Glwe { mask, body }
}

/// GGSW encryption of a scalar `mu ∈ {0,1}` under the GLWE key, returned in Fourier form.
fn ggsw_encrypt_scalar(
    p: &Params,
    fft: &NegacyclicFft,
    glwe_key: &[Vec<u64>],
    mu: u64,
    rng: &mut Rng,
) -> GgswFourier {
    let n = p.poly;
    let kp1 = p.k + 1;
    let zero = vec![0u64; n];
    let m2 = 2 * fft.spectrum_len();
    // Layout: [output-component][digit-row] (transposed) — each MAC output column's
    // spectra are CONTIGUOUS, so the native threaded workers stream one sequential
    // 14KB block per CMux instead of seven strided 2KB chunks (prefetch-friendly).
    // The wasm kernels address by literal offsets either way: same instruction
    // count, bit-identical products — zero gas impact.
    let l = p.pbs_l;
    let mut specs: Vec<Vec<f64>> = Vec::with_capacity(kp1 * l * kp1);
    for i in 0..kp1 {
        for j in 0..l {
            let mut g = glwe_encrypt(p, fft, glwe_key, &zero, rng);
            let weight = 1u64 << (64 - (j as u32 + 1) * p.pbs_baselog);
            g.comp_mut(i)[0] = g.comp_mut(i)[0].wrapping_add(mu.wrapping_mul(weight));
            for c in 0..kp1 {
                // Torus-scale (×2^-64) row spectra: the accumulator lives at torus scale,
                // so digit extraction needs no ·2^-64 — a power-of-two rescale is
                // FP-exact, every downstream rounding is bit-identical.
                specs.push(fft.forward_torus(g.comp(c)).iter().map(|&x| x * 5.421010862427522e-20).collect());
            }
        }
    }
    let mut rows = Vec::with_capacity(kp1 * l * kp1 * m2);
    for oc in 0..kp1 {
        for ij in 0..kp1 * l {
            rows.extend_from_slice(&specs[ij * kp1 + oc]);
        }
    }
    GgswFourier { rows }
}

// ---------------------------------------------------------------------------
// Bootstrap (timed)
// ---------------------------------------------------------------------------

/// One fused CMux step: `acc ← acc + GGSW(μ) ⊡ (X^r·acc − acc)`, entirely in-place.
///
/// The rotate → subtract → decompose chain is a single pass: the gadget digits of
/// `(X^r·acc)[j] − acc[j]` are computed on the fly from two contiguous reads of each
/// component (the negacyclic rotation is two shifted regions, one negated), so the
/// `rotated` / `diff` temporaries never materialize. On the way out, the inverse FFT
/// accumulates directly into `acc` (see `inverse_add_into`), eliminating the `prod`
/// buffer and its read-modify-write pass.
#[allow(clippy::too_many_arguments)]
fn cmux_assign(
    p: &Params,
    fft: &NegacyclicFft,
    ggsw_rows: &[f64],
    acc: &mut GlweAcc,
    r: usize,
    rot: &[u16; 4],
    ws: &mut FftWs,
    first: bool,
    last: bool,
) {
    let kp1 = p.k + 1;
    let l = p.pbs_l;
    let m2 = 2 * fft.spectrum_len();
    let baselog = p.pbs_baselog;
    let base_f = (1u64 << baselog) as f64;

    #[cfg(target_arch = "wasm32")]
    {
        // Generated straight-line MAC for the shipped shape (k+1=7, ℓ=1, M=128); the
        // i=0 variant overwrites, so the accumulator zeroing pass never runs.
        if kp1 == 7 && l == 1 && m2 == 256 {
            // Rotation window into the split [E|O] extension: W = 256−r (direct) or
            // 512−r (X^N sign folded into the negated base). Window parity swaps the
            // even/odd source arrays; the c window is the hi copy (or lo copy for the
            // negated half, which also flips the digit sign — both fold into c_half
            // and the sign-carrying base constant).
            // Window offsets come from the keygen-built table (p1 − p2 = the possibly
            // negated rotated diff; the digit sign rides the operand order).
            let (p1e, p1o, p2e, p2o) = (
                rot[0] as usize,
                rot[1] as usize,
                rot[2] as usize,
                rot[3] as usize,
            );
            let run = |i: usize, acc: &GlweAcc, ws: &mut FftWs| {
                let e = acc.ext(i);
                // SAFETY: e is 512 f64; both windows stay within [0,512); spec slot i
                // is 256 f64.
                unsafe {
                    let sp: &mut [f64; 256] =
                        &mut *(ws.specs.as_mut_ptr() as *mut [f64; 256]); // slot 0: specs is one spectrum on the gen path
                    fft_gen::fwd_ext_a128(e.as_ptr(), p1e, p1o, p2e, p2o, sp);
                }
            };
            if first {
                // Mask conceptually all-zero: body-only — 1 forward FFT and a 1×7 MAC.
                // The mask components are then OVERWRITTEN (inv_set128), so stale
                // scratch never needs a zeroing pass.
                run(6, acc, ws);
                // SAFETY: shapes fixed above.
                unsafe {
                    fft_gen::mac_body7_128(
                        ws.specs.as_ptr(),
                        ggsw_rows.as_ptr(),
                        ws.acc.as_mut_ptr(),
                    );
                }
                // SAFETY: shapes fixed above; the 7 ext components are disjoint
                // regions of the one slab.
                unsafe {
                    fft_gen::inv7_first128(ws.acc.as_ptr(), acc.buf.as_mut_ptr());
                }
                return;
            } else {
                // Whole forward half in one kernel: 7 digit-extracting FFTs + the 7×7
                // MAC, spectra never leaving registers (no specs buffer round-trip).
                // SAFETY: the ext slab is 7×512 f64; windows in-bounds; rows 49×256;
                // acc 7×256 (shapes fixed above).
                unsafe {
                    fft_gen::fwd7_mac128(
                        acc.buf.as_ptr(),
                        p1e,
                        p1o,
                        p2e,
                        p2o,
                        ggsw_rows.as_ptr(),
                        ws.acc.as_mut_ptr(),
                    );
                }
            }
            // SAFETY: shapes fixed above; components are disjoint slab regions.
            unsafe {
                if last {
                    // Fused inverse + sample-extract: the mask untwist values convert
                    // straight to u16 at the extract offsets — the final ext stores,
                    // their reloads and the reversal shuffles all disappear.
                    fft_gen::inv7_last_ext128(ws.acc.as_ptr(), acc.buf.as_ptr(), ws.ext_out.as_mut_ptr());
                    ws.ext_done = true;
                } else {
                    fft_gen::inv7_add128(ws.acc.as_ptr(), acc.buf.as_mut_ptr());
                }
            }
            return;
        }
    }

    let _ = (last, rot); // generic path: table unused, upper copy only
    let base = 1u64 << baselog;
    let mask = base - 1;
    let half = (base >> 1) as i64;
    let offset = ws.offset;
    ws.acc.iter_mut().for_each(|x| *x = 0.0);
    for i in 0..kp1 {
        if first && i < p.k {
            continue; // mask components are all-zero on the first CMux
        }
        let comp = acc.comp(i);
        if l == 1 {
            // Single-level gadget: pure-f64 digit extraction (vectorized on every target).
            decompose_rot_diff(comp, r, base_f, &mut ws.digits[0]);
        } else {
            // Generic shapes: rebuild the rotated difference mod q in u64 from the f64
            // accumulator, then the usual branchless multi-level digit extraction.
            rot_diff_u64(comp, r, &mut ws.diff);
            for lev in 0..l {
                let shift = 64 - (lev as u32 + 1) * baselog;
                for (d, &v) in ws.digits[lev].iter_mut().zip(ws.diff.iter()) {
                    *d = ((((v.wrapping_add(offset) >> shift) & mask) as i64) - half) as f64;
                }
            }
        }
        for j in 0..l {
            fft.forward_digits_into(&ws.digits[j], &mut ws.spec);
            for oc in 0..kp1 {
                let row = (oc * kp1 * l + i * l + j) * m2;
                fma(
                    &mut ws.acc[oc * m2..(oc + 1) * m2],
                    &ws.spec,
                    &ggsw_rows[row..row + m2],
                );
            }
        }
    }
    for oc in 0..kp1 {
        fft.inverse_add_into(&ws.acc[oc * m2..(oc + 1) * m2], acc.comp_mut(oc));
    }
}

/// One generated-shape CMux (k+1=7, ℓ=1, M=128), no shape dispatch: window offsets
/// from the keygen table, three straight kernel calls. wasm only.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn cmux_gen(
    ggsw_rows: &[f64],
    acc: &mut GlweAcc,
    rot: &[u16; 4],
    ws: &mut FftWs,
    first: bool,
    last: bool,
) {
    let (p1e, p1o, p2e, p2o) = (
        rot[0] as usize,
        rot[1] as usize,
        rot[2] as usize,
        rot[3] as usize,
    );
    if first {
        // Mask conceptually all-zero: body-only — one fused forward+untangle+1×7 MAC
        // kernel (spectra never leave registers); the mask components are then
        // OVERWRITTEN (inv7_first128).
        // SAFETY: shapes fixed by the caller's gen-path guard.
        unsafe {
            fft_gen::first128(
                acc.buf.as_ptr().add(6 * 512),
                p1e,
                p1o,
                p2e,
                p2o,
                ggsw_rows.as_ptr(),
                ws.acc.as_mut_ptr(),
            );
            fft_gen::inv7_first128(ws.acc.as_ptr(), acc.buf.as_mut_ptr());
        }
        return;
    }
    // SAFETY: shapes fixed by the caller's gen-path guard; components are disjoint
    // regions of the one slab.
    unsafe {
        fft_gen::fwd7_mac128(
            acc.buf.as_ptr(),
            p1e,
            p1o,
            p2e,
            p2o,
            ggsw_rows.as_ptr(),
            ws.acc.as_mut_ptr(),
        );
        if last {
            fft_gen::inv7_last_ext128(ws.acc.as_ptr(), acc.buf.as_ptr(), ws.ext_out.as_mut_ptr());
            ws.ext_done = true;
        } else {
            fft_gen::inv7_add128(ws.acc.as_ptr(), acc.buf.as_mut_ptr());
        }
    }
}

/// Mod-1 read-out of one torus-scale f64 accumulator coefficient, as `u64` (q-scale).
#[inline]
fn torus_u64(x: f64) -> u64 {
    const TWO64: f64 = 18446744073709551616.0; // 2^64
    let q = x.round_ties_even();
    ((x - q) * TWO64).round_ties_even() as i64 as u64
}

/// Generic-path helper: `dst[j] = (X^r·src − src)[j] mod q` in u64, from the f64 accumulator.
fn rot_diff_u64(src: &[f64], r: usize, dst: &mut [u64]) {
    let n = src.len();
    for (jout, d) in dst.iter_mut().enumerate() {
        let (jsrc, negf) = if r < n {
            if jout < r { (n - r + jout, true) } else { (jout - r, false) }
        } else {
            let rr = r - n;
            if jout < rr { (n - rr + jout, false) } else { (jout - rr, true) }
        };
        let rotv = if negf { -src[jsrc] } else { src[jsrc] };
        *d = torus_u64(rotv).wrapping_sub(torus_u64(src[jout]));
    }
}

/// Single-level gadget digits of `X^r·src − src`, entirely in f64: the digit of a torus
/// value `x` is `round(frac(x·2^-64)·B)` — a mod-1 reduce and a scale-round, all vector
/// ops, no integer conversion anywhere. The negacyclic rotation splits into two
/// contiguous regions (`X^{n+r'} = −X^{r'}`), each a straight vectorizable loop.
#[inline]
fn decompose_rot_diff(src: &[f64], r: usize, base: f64, dst: &mut [f64]) {
    let n = src.len();
    if r < n {
        // rot[j] = −src[n−r+j] for j<r ; src[j−r] for j≥r
        decomp_region::<true>(&src[n - r..], &src[..r], &mut dst[..r], base);
        decomp_region::<false>(&src[..n - r], &src[r..], &mut dst[r..], base);
    } else {
        let r = r - n;
        // rot[j] = src[n−r'+j] for j<r' ; −src[j−r'] for j≥r'
        decomp_region::<false>(&src[n - r..], &src[..r], &mut dst[..r], base);
        decomp_region::<true>(&src[..n - r], &src[r..], &mut dst[r..], base);
    }
}

/// One contiguous region of the rotated-diff digit extraction, pure f64:
/// `dst[i] = round(frac((±rot[i] − c[i])·2^-64)·B)` (`NEG` selects the wrapped region's
/// sign). Two f64x2 lanes per iteration in the scored build, NEON on aarch64,
/// scalar elsewhere.
#[inline]
fn decomp_region<const NEG: bool>(rot: &[f64], c: &[f64], dst: &mut [f64], base: f64) {
    let len = dst.len();
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: the crate is always built with +simd128; all slices have length ≥ len.
        unsafe {
            use core::arch::wasm32::*;
            let rp = rot.as_ptr();
            let cp = c.as_ptr();
            let dp = dst.as_mut_ptr();
            let basev = f64x2_splat(base);
            let chunks = len / 2;
            for k in 0..chunks {
                let o = k * 2;
                let mut rv = v128_load(rp.add(o) as *const v128);
                if NEG {
                    rv = f64x2_neg(rv);
                }
                let cv = v128_load(cp.add(o) as *const v128);
                let t = f64x2_sub(rv, cv);
                let y = f64x2_sub(t, f64x2_nearest(t));
                v128_store(dp.add(o) as *mut v128, f64x2_nearest(f64x2_mul(y, basev)));
            }
            for i in chunks * 2..len {
                let rv = if NEG { -rot[i] } else { rot[i] };
                let t = rv - c[i];
                let y = t - t.round_ties_even();
                dst[i] = (y * base).round_ties_even();
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; slices have length ≥ len.
        unsafe {
            use std::arch::aarch64::*;
            let rp = rot.as_ptr();
            let cp = c.as_ptr();
            let dp = dst.as_mut_ptr();
            let basev = vdupq_n_f64(base);
            let chunks = len / 2;
            for k in 0..chunks {
                let o = k * 2;
                let mut rv = vld1q_f64(rp.add(o));
                if NEG {
                    rv = vnegq_f64(rv);
                }
                let cv = vld1q_f64(cp.add(o));
                let t = vsubq_f64(rv, cv);
                let y = vsubq_f64(t, vrndnq_f64(t));
                vst1q_f64(dp.add(o), vrndnq_f64(vmulq_f64(y, basev)));
            }
            for i in chunks * 2..len {
                let rv = if NEG { -rot[i] } else { rot[i] };
                let t = rv - c[i];
                let y = t - t.round_ties_even();
                dst[i] = (y * base).round_ties_even();
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..len {
        let rv = if NEG { -rot[i] } else { rot[i] };
        let t = rv - c[i];
        let y = t - t.round_ties_even();
        dst[i] = (y * base).round_ties_even();
    }
}

/// Mod-1 read-out of one torus-scale f64 coefficient **at q' = 2^16** (the key-switch
/// modulus): the mod-switch to q' is free — it is the same rounded read-out with a
/// 2^16 scale constant. Centered rounding keeps the mod-switch residual (±2^47 at
/// q-scale, ~2^51.6 after the key sum) well under the 2^57 noise floor.
#[inline]
fn torus_u16(x: f64) -> u16 {
    const TWO16: f64 = 65536.0; // 2^16
    let q = x.round_ties_even();
    ((x - q) * TWO16).round_ties_even() as i64 as u16
}

/// Extract the constant coefficient of the f64 accumulator into an LWE under the
/// flattened GLWE key, directly **mod 2^16** for the u16 key-switch (one mod-1
/// read-out per coefficient, once per bootstrap; the q → 2^32 mod-switch is folded
/// into the read-out constant). On the generated path the components are in split
/// [E|O] layout: acc[2u] = ext[128+u], acc[2u+1] = ext[384+u].
fn sample_extract16(p: &Params, glwe: &GlweAcc) -> (Vec<u16>, u16) {
    let n = p.poly;
    let mut a = vec![0u16; p.k * n];
    let gen_path = cfg!(target_arch = "wasm32") && p.k == 6 && n == 256;
    if gen_path {
        for i in 0..p.k {
            let e = glwe.ext(i);
            a[i * n] = torus_u16(-e[0]); // acc[0] = −(E-lo[0])
            // a[i·n + j] = torus(−acc[n−j]) read NEGATION-FREE from the −acc mirror
            // (the last-CMux inverse maintains the lower copy): even j = 2v: e[128−v];
            // odd j = 2v+1: e[383−v] — reversed contiguous windows, two lanes per pass.
            #[cfg(target_arch = "wasm32")]
            // SAFETY: +simd128 always on; window/store indices stay in-bounds.
            unsafe {
                use core::arch::wasm32::*;
                let two16 = f64x2_splat(65536.0);
                let ep = e.as_ptr();
                let out = a.as_mut_ptr().add(i * n);
                for (src, jbase) in [(128usize, 2usize), (383, 1)] {
                    // lanes v, v+1 read e[src−v], e[src−v−1]
                    let vmax = if src == 128 { 127 } else { 128 };
                    let start = if src == 128 { 1 } else { 0 };
                    let mut v_ = start;
                    while v_ + 1 < start + vmax {
                        let raw = v128_load(ep.add(src - v_ - 1) as *const v128);
                        let x = i64x2_shuffle::<1, 0>(raw, raw);
                        let q = f64x2_nearest(x);
                        let r = f64x2_nearest(f64x2_mul(f64x2_sub(x, q), two16));
                        let j0 = jbase + 2 * (v_ - start);
                        *out.add(j0) = f64x2_extract_lane::<0>(r) as i64 as u16;
                        *out.add(j0 + 2) = f64x2_extract_lane::<1>(r) as i64 as u16;
                        v_ += 2;
                    }
                    while v_ < start + vmax {
                        *out.add(jbase + 2 * (v_ - start)) = torus_u16(e[src - v_]);
                        v_ += 1;
                    }
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                for v_ in 1..128 {
                    a[i * n + 2 * v_] = torus_u16(e[128 - v_]);
                }
                for v_ in 0..128 {
                    a[i * n + 2 * v_ + 1] = torus_u16(e[383 - v_]);
                }
            }
        }
        return (a, torus_u16(-glwe.ext(p.k)[0]));
    }
    for i in 0..p.k {
        let m = glwe.comp(i);
        a[i * n] = torus_u16(m[0]);
        for j in 1..n {
            a[i * n + j] = torus_u16(-m[n - j]);
        }
    }
    let b = torus_u16(glwe.comp(p.k)[0]);
    (a, b)
}

/// Key-switch offset constant in the q' = 2^16 domain: Σ_l center_l·2^(sh_l−48) plus
/// the tail rounding term w_last/2 — centers every digit, rounds the kept window.
const GKOFF16: u16 = {
    let mut o = (KS_SCHED[5].3 >> 49) as u16; // w_last/2 in u16 units (2^(sh-1-48))
    let mut lev = 0;
    while lev < 6 {
        o = o.wrapping_add((KS_SCHED[lev].2 as u16) << (KS_SCHED[lev].0 - 48));
        lev += 1;
    }
    o
};

/// Key-switch an LWE under the flattened GLWE key (dim `k·N`) back to the input key
/// (dim `n`), entirely **mod 2^16** (see `ServerKey::ksk_a`): the extracted LWE is
/// already u16; the output is scaled back to q = 2^64 by a plain `<< 48`.
fn key_switch(p: &Params, ksk_a: &[u16], a16: &[u16], b16: u16) -> Lwe {
    let n8 = (p.n + 7) / 8 * 8;
    #[cfg(target_arch = "wasm32")]
    {
        // Whole key-switch in one generated call: 96 blocks, in-kernel i16x8 digit
        // extraction (offset trick incl. the rounding term), i16x8 body tail.
        if p.ks_l == 6 && p.n == 571 && a16.len() % 16 == 0 {
            let mut ab = vec![0u16; n8 + 1];
            ab[n8] = b16;
            // SAFETY: shapes fixed above; ksk_a holds 96 blocks of [96·576 | 96].
            unsafe {
                fft_gen::ks_all572_u16(ab.as_mut_ptr(), ksk_a.as_ptr(), a16.as_ptr(), GKOFF16);
            }
            let b = (ab[n8] as u64) << 48;
            // widen the full padded width (the pads are zero) and truncate — the
            // scalar tail of the 572-wide variant disappears.
            // the widen kernel overwrites every padded slot — skip the zero-fill
            let mut a = Vec::with_capacity(n8);
            #[allow(clippy::uninit_vec)]
            // SAFETY: set_len before init is sound for u64 (no invalid patterns);
            // ks_widen576 writes all n8 slots before any read. ab has n8 u16.
            unsafe {
                a.set_len(n8);
                fft_gen::ks_widen576(ab.as_ptr(), a.as_mut_ptr());
            }
            a.truncate(p.n);
            return Lwe { a, b };
        }
    }
    let mut a = vec![0u16; n8];
    let mut b = b16;
    let cpb = 16.min(a16.len());
    let bstride = cpb * p.ks_l * n8 + cpb * p.ks_l;
    for (j, aj) in a16.iter().enumerate() {
        let v = aj.wrapping_add(GKOFF16);
        for lev in 0..p.ks_l {
            let (sh, mask_, center, _) = KS_SCHED[lev];
            let d = (((v >> (sh - 48)) & mask_ as u16) as i32) - center as i32;
            if d == 0 {
                continue; // ≈1/B of digits contribute nothing — skip the whole row
            }
            // block layout: a-row l of block g at ksk_a[g·bstride + l·n8 ..]; the b
            // value of (coord c, level lev) sits oct-major after the a-rows.
            let (g, c) = (j / cpb, j % cpb);
            let boff = g * bstride + cpb * p.ks_l * n8 + 8 * ((c / 8) * p.ks_l + lev) + c % 8;
            b = b.wrapping_sub((d as u16).wrapping_mul(ksk_a[boff]));
            let off = g * bstride + (c * p.ks_l + lev) * n8;
            ks_row_mac16(&mut a, &ksk_a[off..off + n8], d as u16);
        }
    }
    Lwe {
        a: a[..p.n].iter().map(|&x| (x as u64) << 48).collect(),
        b: (b as u64) << 48,
    }
}

/// `a[i] -= d·r[i]` (wrapping mod 2^16) over one key-switch row — eight u16 lanes per
/// vector op on wasm (i16x8.mul) and on aarch64 NEON (vmlsq_u16); scalar elsewhere.
/// Rows are zero-padded to a multiple of 8, so there is no tail.
#[inline]
fn ks_row_mac16(a: &mut [u16], r: &[u16], d: u16) {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: the crate is always built with +simd128; lengths are multiples of 8.
        unsafe {
            use core::arch::wasm32::*;
            let n = a.len().min(r.len());
            let ap = a.as_mut_ptr();
            let rp = r.as_ptr();
            let dv = i16x8_splat(d as i16);
            for c in 0..n / 8 {
                let o = c * 8;
                let rv = v128_load(rp.add(o) as *const v128);
                let av = v128_load(ap.add(o) as *const v128);
                v128_store(ap.add(o) as *mut v128, i16x8_sub(av, i16x8_mul(rv, dv)));
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; lengths are multiples of 8.
        unsafe {
            use std::arch::aarch64::*;
            let n = a.len().min(r.len());
            let ap = a.as_mut_ptr();
            let rp = r.as_ptr();
            let dv = vdupq_n_u16(d);
            for c in 0..n / 8 {
                let o = c * 8;
                let rv = vld1q_u16(rp.add(o));
                let av = vld1q_u16(ap.add(o));
                vst1q_u16(ap.add(o), vmlsq_u16(av, rv, dv));
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for (ai, ri) in a.iter_mut().zip(r) {
        *ai = ai.wrapping_sub(d.wrapping_mul(*ri));
    }
}

/// Build the rotated accumulator body directly in torus-scale f64: the LUT box
/// polynomial, rotated by `2n − box/2 − b̃`, evaluated coefficient-by-coefficient —
/// no intermediate u64 polynomial, no double mul_monomial pass.
fn build_rotated_body(p: &Params, lut: &Lut, b_tilde: usize) -> Vec<f64> {
    let n = p.poly;
    let p_eff = p.msg_modulus() as usize;
    let box_size = n / p_eff;
    let delta = p.delta();
    let two_n = 2 * n;
    // out[j] = ±tv[src] with src = (j + b̃ + box/2) mod 2n (negacyclic sign); written
    // straight into the [−acc | acc] extension component.
    let shift = (b_tilde + box_size / 2) % two_n;
    let mut body = vec![0.0f64; n];
    for (j, b) in body.iter_mut().enumerate() {
        let mut src = j + shift;
        let mut sgn = 1.0f64;
        if src >= two_n {
            src -= two_n;
        }
        if src >= n {
            src -= n;
            sgn = -1.0;
        }
        let m = (src / box_size) % p_eff;
        let v = (lut.values[m].wrapping_mul(delta) as i64) as f64;
        *b = sgn * v * 5.421010862427522e-20; // torus scale
    }
    body
}

/// Build the rotated LUT body directly in the split [E-lo|E-hi|O-lo|O-hi] extension
/// layout (torus-scale f64), by runs: `body[j] = sgn·v` is piecewise constant in `j`
/// with breakpoints where `src = (j + shift) mod 2n` crosses a box edge.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn build_split_body(p: &Params, lut: &Lut, b_tilde: usize) -> Vec<f64> {
    let n = p.poly;
    let h = n / 2;
    let p_eff = p.msg_modulus() as usize;
    let box_size = n / p_eff;
    let delta = p.delta();
    let two_n = 2 * n;
    let shift = (b_tilde + box_size / 2) % two_n;
    let mut e = vec![0.0f64; two_n];
    let mut j = 0usize;
    while j < n {
        let src = (j + shift) % two_n;
        let (s_red, sgn) = if src >= n { (src - n, -1.0) } else { (src, 1.0) };
        let m = (s_red / box_size) % p_eff;
        let v = sgn * ((lut.values[m].wrapping_mul(delta) as i64) as f64) * 5.421010862427522e-20;
        let run_end = (j + (box_size - (s_red % box_size))).min(n);
        // split fill by parity half-loops (no per-element branch): even j → E at
        // h + j/2, odd j → O at n + h + j/2; mirrors at −h.
        let nv = -v;
        let mut je = j + (j & 1); // first even ≥ j
        while je < run_end {
            e[h + je / 2] = v;
            e[je / 2] = nv;
            je += 2;
        }
        let mut jo = j | 1; // first odd ≥ j
        while jo < run_end {
            e[n + h + jo / 2] = v;
            e[n + jo / 2] = nv;
            jo += 2;
        }
        j = run_end;
    }
    e
}

/// Native threaded blind rotation: 7 scoped workers, one GLWE component each.
/// Phase A: worker t digit-extracts + forward-FFTs component t into spectrum slot t.
/// Phase B (after a spin barrier): worker t MACs output column t across all 7 digit
/// spectra and inverse-adds into component t. A second barrier separates B from the
/// next CMux's A (which overwrites the spectra). All cross-thread data are the
/// spectra and the barrier words; each component is owned by exactly one worker.
#[cfg(not(target_arch = "wasm32"))]
mod native_mt {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// k=5/N=256: SIX static columns on SIX P-core workers — one produce, one
    /// six-source MAC, one inverse per worker per step. No rotating column, no
    /// helpers, no ownership asymmetry.
    const KP1: usize = 6;

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn tick() -> u64 {
        let v: u64;
        unsafe { std::arch::asm!("mrs {v}, cntvct_el0", v = out(reg) v, options(nomem, nostack)) };
        v
    }
    #[cfg(not(target_arch = "aarch64"))]
    #[inline(always)]
    fn tick() -> u64 {
        0
    }
    pub(super) fn prof_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("BOOT_PROF").is_some())
    }

    struct Shared {
        acc_comps: [*mut f64; KP1],
        comp_len: usize,
        specs: *mut f64, // 4 parities × KP1 slots × 2M
        m2: usize,
        spec_gen: [[AtomicUsize; KP1]; 4],
        consumed: [[AtomicUsize; KP1]; 4],
        /// owner c sets comp_done[c] after its final inverse (tail ranges cross comps)
        comp_done: [AtomicUsize; KP1],
        a16: *mut u16,
        ab_partials: *mut u16, // 6 × (n8 + 1)
        n8: usize,
        ks_l: usize,
        n_lwe: usize,
    }
    unsafe impl Sync for Shared {}

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rotate_extract_ks(
        p: &Params,
        fft: &NegacyclicFft,
        pool: &FftPool,
        bsk_cols: &[f64],
        ksk_a: &[u16],
        rots: &[u16],
        acc: &mut GlweAcc,
        specs: &mut [f64],
        base_f: f64,
    ) -> Lwe {
        let kp1 = p.k + 1;
        debug_assert_eq!(kp1, KP1);
        let m2 = 2 * fft.spectrum_len();
        let comp_len = p.poly;
        let mut comps: Vec<*mut f64> = (0..kp1).map(|i| acc.comp_mut(i).as_mut_ptr()).collect();
        let kn = p.k * p.poly;
        let n8 = (p.n + 7) / 8 * 8;
        let mut a16 = vec![0u16; kn];
        let mut ab_partials = vec![0u16; 6 * (n8 + 1)];
        const ZR: [AtomicUsize; KP1] = [
            AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
            AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
        ];
        let mut acc_arr: [*mut f64; KP1] = [std::ptr::null_mut(); KP1];
        acc_arr.copy_from_slice(&comps);
        let shared = Shared {
            acc_comps: acc_arr,
            comp_len,
            specs: specs.as_mut_ptr(),
            m2,
            spec_gen: [ZR, ZR, ZR, ZR],
            consumed: [ZR, ZR, ZR, ZR],
            comp_done: ZR,
            a16: a16.as_mut_ptr(),
            ab_partials: ab_partials.as_mut_ptr(),
            n8,
            ks_l: p.ks_l,
            n_lwe: p.n,
        };
        comps.clear();
        let nz: Vec<(u32, u16)> = rots
            .iter()
            .enumerate()
            .filter(|&(_, &r)| r != 0)
            .map(|(i, &r)| (i as u32, r))
            .collect();
        let nz = &nz;

        let _ = fft;
        std::thread::scope(|scope| {
            let pool = &*pool;
            let shared = &shared;

            let worker = move |t: usize| {
                let mut digits = vec![0.0f64; shared.comp_len];
                let my_fft = &pool.0[t];
                let mut acc_col = vec![0.0f64; shared.m2];
                let mut prof = [0u64; 6];
                let pon = prof_on();
                macro_rules! pt {
                    ($slot:expr, $body:expr) => {{
                        if pon {
                            let t0 = tick();
                            let r = $body;
                            prof[$slot] += tick().wrapping_sub(t0);
                            r
                        } else {
                            $body
                        }
                    }};
                }
                for (si, &(iu, r16)) in nz.iter().enumerate() {
                    let i = iu as usize;
                    let r = r16 as usize;
                    let step = si + 1;
                    let par = step & 3;
                    let first = si == 0;
                    let prior = (step - 1) / 4;
                    unsafe {
                        let sl = KP1 * shared.m2;
                        // ---- produce my spectrum ----
                        pt!(0, while shared.consumed[par][t].load(Ordering::Acquire) < 5 * prior {
                            std::hint::spin_loop();
                        });
                        let spec_t = std::slice::from_raw_parts_mut(
                            shared.specs.add((par * KP1 + t) * shared.m2),
                            shared.m2,
                        );
                        if first && t < 5 {
                            // mask components are conceptually all-zero on the first CMux
                            spec_t.iter_mut().for_each(|x| *x = 0.0);
                        } else {
                            let comp = std::slice::from_raw_parts(shared.acc_comps[t], shared.comp_len);
                            pt!(1, {
                                decompose_rot_diff(comp, r, base_f, &mut digits);
                                my_fft.forward_digits_into(&digits, spec_t);
                            });
                        }
                        shared.spec_gen[par][t].store(step, Ordering::Release);
                        // ---- consume my column ----
                        let colbase = ((t * shared.n_lwe + i) * KP1) * shared.m2;
                        let colrows = &bsk_cols[colbase..colbase + sl];
                        if first {
                            // only src 5 (the body) contributes on the first CMux
                            acc_col.iter_mut().for_each(|x| *x = 0.0);
                            pt!(2, while shared.spec_gen[par][5].load(Ordering::Acquire) != step {
                                std::hint::spin_loop();
                            });
                            let spec = std::slice::from_raw_parts(
                                shared.specs.add((par * KP1 + 5) * shared.m2),
                                shared.m2,
                            );
                            pt!(3, fma(&mut acc_col, spec, &colrows[5 * shared.m2..6 * shared.m2]));
                        } else {
                            let mut pairs: [(*const f64, *const f64); KP1] =
                                [(std::ptr::null(), std::ptr::null()); KP1];
                            let mut tcur = 0usize;
                            let tend = sl;
                            let mut tsink = 0.0f64;
                            for k in 0..KP1 {
                                let src = (t + k) % KP1;
                                pt!(2, while shared.spec_gen[par][src].load(Ordering::Acquire) != step {
                                    if tcur < tend {
                                        tsink += *colrows.get_unchecked(tcur);
                                        tcur += 16;
                                    } else {
                                        std::hint::spin_loop();
                                    }
                                });
                                let sp = shared.specs.add((par * KP1 + src) * shared.m2) as *const f64;
                                // eager pull of the freshly-published remote spectrum
                                if src != t {
                                    let mut so = 0usize;
                                    while so < shared.m2 {
                                        tsink += *sp.add(so);
                                        so += 16;
                                    }
                                }
                                pairs[k] = (sp, colrows.as_ptr().add(src * shared.m2));
                                // incremental MAC: fire each 2-pair chunk as soon as
                                // its spectra are in — the remaining waits overlap the
                                // multiply instead of preceding it
                                if k == 1 {
                                    pt!(3, fft::fma7_set(&mut acc_col, &pairs[..2], true));
                                } else if k >= 2 && k < 5 {
                                    pt!(3, fft::fma7_set(&mut acc_col, &pairs[k..k + 1], false));
                                }
                            }
                            std::hint::black_box(tsink);
                            pt!(3, fft::fma7_set(&mut acc_col, &pairs[5..], false));
                        }
                        let comp = std::slice::from_raw_parts_mut(shared.acc_comps[t], shared.comp_len);
                        pt!(4, my_fft.inverse_add_into(&acc_col, comp));
                        // ---- sign off ----
                        for src in 0..KP1 {
                            if src == t {
                                continue;
                            }
                            shared.consumed[par][src].fetch_add(1, Ordering::Release);
                        }
                    }
                }
                shared.comp_done[t].store(1, Ordering::Release);
                // ---- fused tail: extract + key-switch my coordinate range ----
                let t_tail = if pon { tick() } else { 0 };
                tail(shared, ksk_a, t);
                if pon {
                    prof[5] = tick().wrapping_sub(t_tail);
                    let us = |v: u64| v as f64 / 24.0;
                    eprintln!(
                        "prof w{t}: gate {:7.1}us  fwd {:7.1}us  wait {:7.1}us  mac {:7.1}us  inv {:7.1}us  tail {:7.1}us",
                        us(prof[0]), us(prof[1]), us(prof[2]), us(prof[3]), us(prof[4]), us(prof[5])
                    );
                }
            };
            for t in 1..6 {
                scope.spawn(move || worker(t));
            }
            worker(0);
        });

        // body read-out + partial reduction + widen (serial, ~10 us)
        let b16_body = torus_u16(acc.comp(p.k)[0]);
        let mut ab = vec![0u16; n8 + 1];
        for w in 0..6usize {
            let part = &ab_partials[w * (n8 + 1)..(w + 1) * (n8 + 1)];
            for (dst, &x) in ab.iter_mut().zip(part) {
                *dst = dst.wrapping_add(x);
            }
        }
        let b = ((b16_body.wrapping_add(ab[n8]) as u64) << 48) as u64;
        let mut a = vec![0u64; p.n];
        for (dst, &x) in a.iter_mut().zip(&ab[..p.n]) {
            *dst = (x as u64) << 48;
        }
        Lwe { a, b }
    }

    /// Tail: kn = 5·256 = 1280 coordinates; worker w takes coords
    /// [ceil-split ranges]; a range may cross component boundaries, so the owning
    /// component is derived per coordinate and its completion flag awaited.
    fn tail(shared: &Shared, ksk_a: &[u16], w: usize) {
        unsafe {
            let n = shared.comp_len; // 256
            let n8 = shared.n8;
            let kn = 5 * n; // mask coordinates only
            let lo = kn * w / 6;
            let hi = kn * (w + 1) / 6;
            let ab = std::slice::from_raw_parts_mut(shared.ab_partials.add(w * (n8 + 1)), n8 + 1);
            let cpb = 16usize;
            let bstride = cpb * shared.ks_l * n8 + cpb * shared.ks_l;
            let mut b_par = 0u16;
            let mut cprev = usize::MAX;
            for j in lo..hi {
                let c = j / n;
                if c != cprev {
                    while shared.comp_done[c].load(Ordering::Acquire) == 0 {
                        std::hint::spin_loop();
                    }
                    cprev = c;
                }
                let m = std::slice::from_raw_parts(shared.acc_comps[c], n);
                let jj = j - c * n;
                let aj = if jj == 0 {
                    torus_u16(m[0])
                } else {
                    torus_u16(-m[n - jj])
                };
                *shared.a16.add(j) = aj;
                let v = aj.wrapping_add(GKOFF16);
                for lev in 0..shared.ks_l {
                    let (sh, mask_, center, _) = KS_SCHED[lev];
                    let d = (((v >> (sh - 48)) & mask_ as u16) as i32) - center as i32;
                    if d == 0 {
                        continue;
                    }
                    let (g, cc) = (j / cpb, j % cpb);
                    let boff = g * bstride + cpb * shared.ks_l * n8 + 8 * ((cc / 8) * shared.ks_l + lev) + cc % 8;
                    b_par = b_par.wrapping_sub((d as u16).wrapping_mul(ksk_a[boff]));
                    let off = g * bstride + (cc * shared.ks_l + lev) * n8;
                    ks_row_mac16(&mut ab[..n8], &ksk_a[off..off + n8], d as u16);
                }
            }
            ab[n8] = b_par;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native_ginx {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// GINX 2-bit groups at k=5/N=256: per group, worker w produces the THREE
    /// rotation spectra of ITS OWN component (thread-hot, zero cross-core produce
    /// dependencies), then MACs its column over all 18 (product, source) pairs and
    /// runs one summed inverse. 286 groups replace 571 serial steps.
    const KP1: usize = 6;
    const SLOTS: usize = 18; // slot f = src*3 + p

    pub(super) fn ginx_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("GINX").is_some())
    }

    struct Shared {
        acc_comps: [*mut f64; KP1],
        comp_len: usize,
        specs: *mut f64, // 2 parities × SLOTS × 2M
        m2: usize,
        spec_gen: [[AtomicUsize; SLOTS]; 2],
        consumed: [[AtomicUsize; SLOTS]; 2],
        /// set once by worker c after its final inverse (tail sync)
        comp_done: [AtomicUsize; KP1],
        a16: *mut u16,
        ab_partials: *mut u16,
        n8: usize,
        ks_l: usize,
        groups: usize,
    }
    unsafe impl Sync for Shared {}

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rotate_extract_ks(
        p: &Params,
        fft: &NegacyclicFft,
        pool: &FftPool,
        bsk_ginx: &[f64],
        ksk_a: &[u16],
        grots: &[[u16; 3]],
        acc: &mut GlweAcc,
        specs: &mut [f64],
        base_f: f64,
    ) -> Lwe {
        let kp1 = p.k + 1;
        debug_assert_eq!(kp1, KP1);
        let m2 = 2 * fft.spectrum_len();
        let comp_len = p.poly;
        let groups = grots.len();
        let mut comps: Vec<*mut f64> = (0..kp1).map(|i| acc.comp_mut(i).as_mut_ptr()).collect();
        let kn = p.k * p.poly;
        let n8 = (p.n + 7) / 8 * 8;
        let mut a16 = vec![0u16; kn];
        let mut ab_partials = vec![0u16; 6 * (n8 + 1)];
        const Z6: [AtomicUsize; KP1] = [
            AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
            AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
        ];
        const Z18: [AtomicUsize; SLOTS] = [
            AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
            AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
            AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
            AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
            AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
            AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
        ];
        let mut acc_arr: [*mut f64; KP1] = [std::ptr::null_mut(); KP1];
        acc_arr.copy_from_slice(&comps);
        let shared = Shared {
            acc_comps: acc_arr,
            comp_len,
            specs: specs.as_mut_ptr(),
            m2,
            spec_gen: [Z18, Z18],
            consumed: [Z18, Z18],
            comp_done: Z6,
            a16: a16.as_mut_ptr(),
            ab_partials: ab_partials.as_mut_ptr(),
            n8,
            ks_l: p.ks_l,
            groups,
        };
        comps.clear();

        let _ = fft;
        std::thread::scope(|scope| {
            let pool = &*pool;
            let shared = &shared;

            let worker = move |t: usize| {
                let mut digits = vec![0.0f64; shared.comp_len];
                let my_fft = &pool.0[t];
                let mut acc_col = vec![0.0f64; shared.m2];
                for gi in 0..shared.groups {
                    let step = gi + 1;
                    let par = step & 1;
                    let first = gi == 0;
                    let prior = (step - 1) / 2;
                    unsafe {
                        let sl3 = 3 * KP1 * shared.m2;
                        // ---- produce the three rotation spectra of MY component ----
                        for pidx in 0..3usize {
                            let f = t * 3 + pidx;
                            while shared.consumed[par][f].load(Ordering::Acquire) < 5 * prior {
                                std::hint::spin_loop();
                            }
                            let r = grots[gi][pidx] as usize;
                            let spec_f = std::slice::from_raw_parts_mut(
                                shared.specs.add((par * SLOTS + f) * shared.m2),
                                shared.m2,
                            );
                            if r == 0 || (first && t < 5) {
                                spec_f.iter_mut().for_each(|x| *x = 0.0);
                            } else {
                                let comp = std::slice::from_raw_parts(shared.acc_comps[t], shared.comp_len);
                                decompose_rot_diff(comp, r, base_f, &mut digits);
                                my_fft.forward_digits_into(&digits, spec_f);
                            }
                            shared.spec_gen[par][f].store(step, Ordering::Release);
                        }
                        // ---- MAC my column over all 18 pairs (incremental) ----
                        let colbase = ((t * shared.groups + gi) * 3 * KP1) * shared.m2;
                        let colrows = &bsk_ginx[colbase..colbase + sl3];
                        let mut pairs: [(*const f64, *const f64); SLOTS] =
                            [(std::ptr::null(), std::ptr::null()); SLOTS];
                        let mut tcur = 0usize;
                        let tend = sl3;
                        let mut tsink = 0.0f64;
                        for j in 0..SLOTS {
                            // own component's three products first, then spread
                            let src = (t + j / 3) % KP1;
                            let pidx = j % 3;
                            let f = src * 3 + pidx;
                            while shared.spec_gen[par][f].load(Ordering::Acquire) != step {
                                if tcur < tend {
                                    tsink += *colrows.get_unchecked(tcur);
                                    tcur += 16;
                                } else {
                                    std::hint::spin_loop();
                                }
                            }
                            let sp = shared.specs.add((par * SLOTS + f) * shared.m2) as *const f64;
                            if src != t {
                                let mut so = 0usize;
                                while so < shared.m2 {
                                    tsink += *sp.add(so);
                                    so += 16;
                                }
                            }
                            pairs[j] = (sp, colrows.as_ptr().add((pidx * KP1 + src) * shared.m2));
                            // fire incrementally: own trio first, then per-trio
                            if j == 2 {
                                fft::fma7_set(&mut acc_col, &pairs[..3], true);
                            } else if j >= 5 && j % 3 == 2 && j < SLOTS - 1 {
                                fft::fma7_set(&mut acc_col, &pairs[j - 2..j + 1], false);
                            }
                        }
                        std::hint::black_box(tsink);
                        fft::fma7_set(&mut acc_col, &pairs[15..], false);
                        // ---- one summed inverse into my component ----
                        let comp = std::slice::from_raw_parts_mut(shared.acc_comps[t], shared.comp_len);
                        my_fft.inverse_add_into(&acc_col, comp);
                        // ---- sign off the fifteen slots I did not produce ----
                        for f in 0..SLOTS {
                            if f / 3 == t {
                                continue;
                            }
                            shared.consumed[par][f].fetch_add(1, Ordering::Release);
                        }
                    }
                }
                shared.comp_done[t].store(1, Ordering::Release);
                ginx_tail(shared, ksk_a, t);
            };
            for t in 1..6 {
                scope.spawn(move || worker(t));
            }
            worker(0);
        });

        // body read-out + partial reduction + widen
        let b16_body = torus_u16(acc.comp(p.k)[0]);
        let mut ab = vec![0u16; n8 + 1];
        for w in 0..6usize {
            let part = &ab_partials[w * (n8 + 1)..(w + 1) * (n8 + 1)];
            for (dst, &x) in ab.iter_mut().zip(part) {
                *dst = dst.wrapping_add(x);
            }
        }
        let b = ((b16_body.wrapping_add(ab[n8]) as u64) << 48) as u64;
        let mut a = vec![0u64; p.n];
        for (dst, &x) in a.iter_mut().zip(&ab[..p.n]) {
            *dst = (x as u64) << 48;
        }
        Lwe { a, b }
    }

    /// Tail: kn = 5·256 = 1280 coords, ceil-split six ways; ranges may cross
    /// component boundaries — wait on each component's completion flag.
    fn ginx_tail(shared: &Shared, ksk_a: &[u16], w: usize) {
        unsafe {
            let n = shared.comp_len;
            let n8 = shared.n8;
            let kn = 5 * n;
            let lo = kn * w / 6;
            let hi = kn * (w + 1) / 6;
            let ab = std::slice::from_raw_parts_mut(shared.ab_partials.add(w * (n8 + 1)), n8 + 1);
            let cpb = 16usize;
            let bstride = cpb * shared.ks_l * n8 + cpb * shared.ks_l;
            let mut b_par = 0u16;
            let mut cprev = usize::MAX;
            for j in lo..hi {
                let c = j / n;
                if c != cprev {
                    while shared.comp_done[c].load(Ordering::Acquire) == 0 {
                        std::hint::spin_loop();
                    }
                    cprev = c;
                }
                let m = std::slice::from_raw_parts(shared.acc_comps[c], n);
                let jj = j - c * n;
                let aj = if jj == 0 {
                    torus_u16(m[0])
                } else {
                    torus_u16(-m[n - jj])
                };
                *shared.a16.add(j) = aj;
                let v = aj.wrapping_add(GKOFF16);
                for lev in 0..shared.ks_l {
                    let (sh, mask_, center, _) = KS_SCHED[lev];
                    let d = (((v >> (sh - 48)) & mask_ as u16) as i32) - center as i32;
                    if d == 0 {
                        continue;
                    }
                    let (g, cc) = (j / cpb, j % cpb);
                    let boff = g * bstride + cpb * shared.ks_l * n8 + 8 * ((cc / 8) * shared.ks_l + lev) + cc % 8;
                    b_par = b_par.wrapping_sub((d as u16).wrapping_mul(ksk_a[boff]));
                    let off = g * bstride + (cc * shared.ks_l + lev) * n8;
                    ks_row_mac16(&mut ab[..n8], &ksk_a[off..off + n8], d as u16);
                }
            }
            ab[n8] = b_par;
        }
    }
}

/// Programmable bootstrap: refresh `ct` (LWE under `s`) while applying `lut`. Returns a
/// fresh LWE under `s` encrypting `lut[message]`. This is the timed operation.
pub fn bootstrap(sk: &ServerKey, ct: &Lwe, lut: &Lut) -> Lwe {
    let p = &sk.params;
    let fft = &sk.fft;
    let n = p.poly;
    let log2_2n = (2 * n).trailing_zeros();

    // 1. Accumulator = test polynomial rotated by -b̃ (trivial GLWE), torus-scale f64.
    let b_tilde = mod_switch(ct.b, log2_2n);
    let gen_path = cfg!(target_arch = "wasm32") && p.k == 6 && n == 256;
    let mut acc = if gen_path {
        // Generated path: build the body DIRECTLY in the split [E-lo|E-hi|O-lo|O-hi]
        // extension layout with run fills — the box test polynomial is piecewise
        // constant (≤3 runs), so the per-coefficient div/mod chain and the separate
        // split repack both disappear.
        GlweAcc::from_split_body(p.k, build_split_body(p, lut, b_tilde))
    } else {
        GlweAcc::trivial(p.k, build_rotated_body(p, lut, b_tilde))
    };

    // 2. Blind rotation: n fused in-place CMux steps, reusing scratch buffers.
    let mut ws = FftWs::new(p, fft.spectrum_len());
    #[cfg(not(target_arch = "wasm32"))]
    {
        if p.k + 1 == 6 && p.pbs_l == 1 {
            // Native: SIX workers, SIX static columns — one produce + one MAC + one
            // inverse per worker per step, no rotating column, no helpers.
            let rots: Vec<u16> = ct.a.iter().map(|&x| mod_switch(x, log2_2n) as u16).collect();
            let base_f = (1u64 << p.pbs_baselog) as f64;
            if native_ginx::ginx_on() {
                // GINX 2-bit groups: 286 groups; worker w produces the THREE
                // rotations of its own component (thread-hot), one summed inverse
                // per column per group — the serial step count halves.
                let two_n = (2 * n) as u32;
                let groups = p.n / 2 + (p.n & 1);
                let mut grots: Vec<[u16; 3]> = Vec::with_capacity(groups);
                for g in 0..groups {
                    let r1 = rots[2 * g];
                    let r2 = if 2 * g + 1 < p.n { rots[2 * g + 1] } else { 0 };
                    let r12 = ((r1 as u32 + r2 as u32) % two_n) as u16;
                    grots.push([r1, r2, r12]);
                }
                let mut specs = vec![0.0f64; 2 * 18 * 2 * fft.spectrum_len()];
                return native_ginx::rotate_extract_ks(
                    p, fft, &sk.fft_pool, &sk.bsk_ginx, &sk.ksk_a, &grots, &mut acc, &mut specs, base_f,
                );
            }
            let mut specs = vec![0.0f64; 4 * 6 * 2 * fft.spectrum_len()];
            return native_mt::rotate_extract_ks(
                p, fft, &sk.fft_pool, &sk.bsk_cols, &sk.ksk_a, &rots, &mut acc, &mut specs, base_f,
            );
        }
    }
    let last_idx = (0..p.n)
        .rev()
        .find(|&i| mod_switch(ct.a[i], log2_2n) != 0)
        .unwrap_or(0);
    let mut first = true;
    let ggsw_len = (p.k + 1) * (p.k + 1) * p.pbs_l * 2 * fft.spectrum_len();
    #[cfg(target_arch = "wasm32")]
    {
        if gen_path && p.pbs_l == 1 {
            // Specialized generated-shape rotation loop: the kernel-shape checks,
            // parameter loads and dispatch branches leave the per-CMux path, and the
            // first/last CMuxes are PEELED so the steady-state body carries no
            // per-iteration `first` / `last` tests — mod-switch, window lookup,
            // two kernel calls.
            let _ = first;
            let mut iter = ct.a.iter().zip(sk.bsk.chunks_exact(ggsw_len)).enumerate();
            // peeled first nonzero rotation
            let mut fidx = usize::MAX;
            for (i, (ai, bsk_i)) in iter.by_ref() {
                let a_tilde = mod_switch(*ai, log2_2n);
                if a_tilde == 0 {
                    continue; // X^0 ⇒ no-op CMux
                }
                let rot = unsafe { sk.rot_tab.get_unchecked(a_tilde) };
                cmux_gen(bsk_i, &mut acc, rot, &mut ws, true, false);
                fidx = i;
                break;
            }
            if fidx >= last_idx {
                // degenerate: zero or one nonzero rotation — no fused extract ran
                let (a16, b16) = sample_extract16(p, &acc);
                return key_switch(p, &sk.ksk_a, &a16, b16);
            }
            // steady state: everything strictly before the last nonzero rotation
            for i in fidx + 1..last_idx {
                // SAFETY: i < last_idx < n; bsk holds n GGSW blocks.
                let a_tilde = mod_switch(unsafe { *ct.a.get_unchecked(i) }, log2_2n);
                if a_tilde == 0 {
                    continue;
                }
                let rot = unsafe { sk.rot_tab.get_unchecked(a_tilde) };
                let bsk_i = unsafe { sk.bsk.get_unchecked(i * ggsw_len..(i + 1) * ggsw_len) };
                cmux_gen(bsk_i, &mut acc, rot, &mut ws, false, false);
            }
            // peeled last CMux (fused inverse + sample-extract)
            {
                let a_tilde = mod_switch(ct.a[last_idx], log2_2n);
                let bsk_i = &sk.bsk[last_idx * ggsw_len..(last_idx + 1) * ggsw_len];
                let rot = unsafe { sk.rot_tab.get_unchecked(a_tilde) };
                cmux_gen(bsk_i, &mut acc, rot, &mut ws, false, true);
            }
            let b16 = ws.ext_out[6 * 256];
            return key_switch(p, &sk.ksk_a, &ws.ext_out[..6 * 256], b16);
        }
    }
    for (i, (ai, bsk_i)) in ct.a.iter().zip(sk.bsk.chunks_exact(ggsw_len)).enumerate() {
        let a_tilde = mod_switch(*ai, log2_2n);
        if a_tilde == 0 {
            continue; // X^0 ⇒ no-op CMux
        }
        // SAFETY: rot_tab has 2N entries; a_tilde < 2N by the mod_switch mask.
        let rot = unsafe { sk.rot_tab.get_unchecked(a_tilde) };
        cmux_assign(p, fft, bsk_i, &mut acc, a_tilde, rot, &mut ws, first, i == last_idx);
        first = false;
    }

    // 3. Sample-extract the constant term (already mod 2^16) — fused into the final
    // CMux's inverse on the generated path — then key-switch back to the input key
    // in the u16 domain.
    if ws.ext_done {
        let b16 = ws.ext_out[6 * 256];
        return key_switch(p, &sk.ksk_a, &ws.ext_out[..6 * 256], b16);
    }
    let (a16, b16) = sample_extract16(p, &acc);
    key_switch(p, &sk.ksk_a, &a16, b16)
}
