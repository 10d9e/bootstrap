//! Approximate negacyclic polynomial multiplication via an f64 complex FFT — the
//! "lighter transform" TFHE uses. FFT rounding error lands in the low bits, well below the
//! LWE noise floor, so it is harmless for bootstrapping.
//!
//! For `R = Z_q[X]/(X^N + 1)` with **real** coefficients we use a length-`N/2` complex FFT:
//! pack even/odd coefficients into one complex stream, run a half-size *negacyclic* DFT (a
//! cyclic FFT pre-twisted by `ψ^j`, `ψ = exp(-iπ/M)`, `M = N/2`), then untangle the even/odd
//! negacyclic sub-spectra with a final radix-2 step. This halves the FFT size (and all the
//! spectral pointwise work) vs a full length-`N` transform. Torus (`u64`) is carried as
//! centered `i64 → f64`.
//!
//! The length-`M` complex FFT is a **hand-written, allocation-free, split-format** (SoA: real
//! and imaginary parts in separate arrays) **radix-4** Cooley–Tukey (each radix-4 stage fuses
//! two radix-2 stages, halving the memory passes), with one trailing radix-2 stage when
//! `log2 M` is odd. SoA layout lets the negacyclic twist fuse into the load, the untangle into
//! the store, and the butterfly loops vectorize cleanly (see [`simd`]). No external FFT crate —
//! `num_complex::Complex` is only the public `(re, im)` value type at the spectrum boundary.
//!
//! This whole file is editable — swap it for an NTT, a different FFT, target SIMD, etc.

use rustfft::num_complex::Complex;
use std::cell::RefCell;

type Cf = Complex<f64>;

/// A spectrum of a degree-`<N` real polynomial: `M = N/2` complex values in **split format**,
/// a flat `[re(0..M) | im(M..2M)]` `f64` array. SoA so the pointwise MAC ([`fma`]) and the
/// FFT↔spectrum boundary vectorize without AoS shuffles.
pub type Fourier = Vec<f64>;

/// Per-call SoA scratch (real/imag arrays of length `M`).
struct Scratch {
    re: Vec<f64>,
    im: Vec<f64>,
}

/// Twiddles for one fused **radix-4** stage over `4·h`-sized blocks (quad stride `h`). `wa = ω_2h^j`
/// is the inner (radix-2) twiddle; `w0 = ω_4h^j` the outer; both `j = 0..h`, unit stride. `_f`/`_i`
/// are forward / inverse (conjugated) imaginary parts.
struct R4Stage {
    h: usize,
    wa_re: Vec<f64>,
    wa_im_f: Vec<f64>,
    wa_im_i: Vec<f64>,
    w0_re: Vec<f64>,
    w0_im_f: Vec<f64>,
    w0_im_i: Vec<f64>,
}

/// Twiddles for a trailing radix-2 stage (`w[j] = ω_2h^j`, `j = 0..half`).
struct R2Stage {
    half: usize,
    wr: Vec<f64>,
    wi_f: Vec<f64>,
    wi_i: Vec<f64>,
}

/// Reusable negacyclic-FFT context (size `N`, internal half-size `M = N/2`).
pub struct NegacyclicFft {
    n: usize,
    m: usize,
    bitrev: Vec<u32>,           // bit-reversal permutation of 0..M
    r4: Vec<R4Stage>,           // fused radix-4 stages (quad stride h = 1,4,16,…)
    tail: Option<R2Stage>,      // trailing radix-2 stage when log2(M) is odd
    twist: Vec<Cf>,             // ψ_M^j = exp(-iπ j / M)
    twist_re: Vec<f64>,         // Re ψ_M^j, split for SIMD (twist-pack)
    twist_im: Vec<f64>,
    untwist_re: Vec<f64>,       // Re (conj(ψ_M^j)/M), split for SIMD
    untwist_im: Vec<f64>,       // Im untwist_scaled
    omega_re: Vec<f64>,         // Re exp(-iπ(2k+1)/N) (split, untangle)
    omega_im: Vec<f64>,
    oih_re: Vec<f64>,           // Re (0.5/omega[k]) (split, inverse omega-manip)
    oih_im: Vec<f64>,
    scratch: RefCell<Scratch>,
}

impl NegacyclicFft {
    pub fn new(n: usize) -> Self {
        assert!(n % 2 == 0);
        let m = n / 2;
        assert!(m.is_power_of_two(), "half-size M = N/2 must be a power of two");

        let bits = m.trailing_zeros();
        let bitrev: Vec<u32> = (0..m)
            .map(|i| (i as u32).reverse_bits() >> (32 - bits))
            .collect();

        // Fused radix-4 stages: quad stride h = 1, 4, 16, …, each covering two radix-2 stages
        // (sub-transform sizes 2h then 4h). After k stages the transform size is 4^k = h.
        let mut r4 = Vec::new();
        let mut h = 1usize;
        while 4 * h <= m {
            let l2 = 2 * h; // inner sub-transform size
            let l4 = 4 * h; // outer sub-transform size
            let wa: Vec<Cf> = (0..h)
                .map(|j| Complex::from_polar(1.0, -2.0 * std::f64::consts::PI * j as f64 / l2 as f64))
                .collect();
            let w0: Vec<Cf> = (0..h)
                .map(|j| Complex::from_polar(1.0, -2.0 * std::f64::consts::PI * j as f64 / l4 as f64))
                .collect();
            r4.push(R4Stage {
                h,
                wa_re: wa.iter().map(|c| c.re).collect(),
                wa_im_f: wa.iter().map(|c| c.im).collect(),
                wa_im_i: wa.iter().map(|c| -c.im).collect(),
                w0_re: w0.iter().map(|c| c.re).collect(),
                w0_im_f: w0.iter().map(|c| c.im).collect(),
                w0_im_i: w0.iter().map(|c| -c.im).collect(),
            });
            h *= 4;
        }
        // Trailing radix-2 stage if log2(M) is odd (h covered only half of M).
        let tail = if h < m {
            let len = 2 * h; // == m
            debug_assert_eq!(len, m);
            let w: Vec<Cf> = (0..h)
                .map(|j| Complex::from_polar(1.0, -2.0 * std::f64::consts::PI * j as f64 / len as f64))
                .collect();
            Some(R2Stage {
                half: h,
                wr: w.iter().map(|c| c.re).collect(),
                wi_f: w.iter().map(|c| c.im).collect(),
                wi_i: w.iter().map(|c| -c.im).collect(),
            })
        } else {
            None
        };

        let twist: Vec<Cf> = (0..m)
            .map(|j| Complex::from_polar(1.0, -std::f64::consts::PI * j as f64 / m as f64))
            .collect();
        let twist_re = twist.iter().map(|c| c.re).collect();
        let twist_im = twist.iter().map(|c| c.im).collect();
        let untwist_scaled: Vec<Cf> = twist.iter().map(|w| w.conj() / m as f64).collect();
        let untwist_re = untwist_scaled.iter().map(|c| c.re).collect();
        let untwist_im = untwist_scaled.iter().map(|c| c.im).collect();
        let omega: Vec<Cf> = (0..m)
            .map(|k| Complex::from_polar(1.0, -std::f64::consts::PI * (2 * k + 1) as f64 / n as f64))
            .collect();
        let omega_re = omega.iter().map(|w| w.re).collect();
        let omega_im = omega.iter().map(|w| w.im).collect();
        let omega_inv_half: Vec<Cf> = omega.iter().map(|w| 0.5 / w).collect();
        let oih_re = omega_inv_half.iter().map(|c| c.re).collect();
        let oih_im = omega_inv_half.iter().map(|c| c.im).collect();
        Self {
            n,
            m,
            bitrev,
            r4,
            tail,
            twist,
            twist_re,
            twist_im,
            untwist_re,
            untwist_im,
            omega_re,
            omega_im,
            oih_re,
            oih_im,
            scratch: RefCell::new(Scratch {
                re: vec![0.0; m],
                im: vec![0.0; m],
            }),
        }
    }

    pub fn n(&self) -> usize {
        self.n
    }
    pub fn spectrum_len(&self) -> usize {
        self.m
    }

    /// In-place length-`M` complex FFT (radix-4 + optional radix-2 DIT, split format, no
    /// normalization), matching rustfft's unnormalized convention. `forward` selects sign.
    /// Input in natural order (does the bit-reversal); used by the correctness test.
    #[cfg(test)]
    fn transform(&self, re: &mut [f64], im: &mut [f64], forward: bool) {
        let m = self.m;
        let rev = &self.bitrev;
        for i in 0..m {
            let j = rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        self.stages(re, im, forward);
    }

    /// The DIT stage loop, **assuming input is already bit-reversed**. The hot paths fold the
    /// bit-reversal into their load (twist-pack / omega) so it costs no extra pass.
    #[inline]
    fn stages(&self, re: &mut [f64], im: &mut [f64], forward: bool) {
        let m = self.m;
        let isign = if forward { 1.0 } else { -1.0 };
        #[cfg(target_arch = "aarch64")]
        {
            // Specialized M=128 pipeline: stage structure r4(h=1)·r4(h=4)·r4(h=16)·r2(h=64)
            // with static trip counts, all butterflies inlined and the short h=4 stage's
            // twiddles hoisted across its 8 blocks. Bit-identical math to the generic path.
            if m == 128 {
                debug_assert!(self.r4.len() == 3 && self.tail.is_some());
                let st4 = &self.r4[1];
                let st16 = &self.r4[2];
                let t = self.tail.as_ref().unwrap();
                let (wa4, w04, wa16, w016, wr, wi) = if forward {
                    (&st4.wa_im_f, &st4.w0_im_f, &st16.wa_im_f, &st16.w0_im_f, &t.wr, &t.wi_f)
                } else {
                    (&st4.wa_im_i, &st4.w0_im_i, &st16.wa_im_i, &st16.w0_im_i, &t.wr, &t.wi_i)
                };
                // SAFETY: NEON baseline on aarch64; all slices sized for M=128.
                unsafe {
                    simd::stages128_neon(
                        re, im, isign,
                        &st4.wa_re, wa4, &st4.w0_re, w04,
                        &st16.wa_re, wa16, &st16.w0_re, w016,
                        wr, wi,
                    );
                }
                return;
            }
        }
        for st in &self.r4 {
            // h=1 is twiddle-free (all ω^0): a dedicated kernel does the whole pass with
            // pure vertical SIMD (stride-4 deinterleaved loads), instead of per-block
            // scalar fallback in the generic butterfly.
            if st.h == 1 {
                simd::butterfly4_h1(re, im, m, isign);
                continue;
            }
            let (wa_im, w0_im) = if forward {
                (&st.wa_im_f, &st.w0_im_f)
            } else {
                (&st.wa_im_i, &st.w0_im_i)
            };
            let block = 4 * st.h;
            let mut base = 0;
            while base < m {
                simd::butterfly4(
                    &mut re[base..base + block],
                    &mut im[base..base + block],
                    &st.wa_re,
                    wa_im,
                    &st.w0_re,
                    w0_im,
                    st.h,
                    isign,
                );
                base += block;
            }
        }
        if let Some(st) = &self.tail {
            let wi = if forward { &st.wi_f } else { &st.wi_i };
            let len = st.half << 1;
            let mut start = 0;
            while start < m {
                simd::butterfly2(
                    &mut re[start..start + len],
                    &mut im[start..start + len],
                    &st.wr,
                    wi,
                    st.half,
                );
                start += len;
            }
        }
    }

    fn forward(&self, real: impl Fn(usize) -> f64) -> Fourier {
        let m = self.m;
        let mut sc = self.scratch.borrow_mut();
        let Scratch { re, im } = &mut *sc;
        for j in 0..m {
            let cr = real(2 * j);
            let ci = real(2 * j + 1);
            let t = self.twist[j];
            let r = self.bitrev[j] as usize; // fold bit-reversal into the load
            re[r] = cr * t.re - ci * t.im;
            im[r] = cr * t.im + ci * t.re;
        }
        self.stages(re, im, true);
        let mut spec = vec![0.0; 2 * m];
        self.untangle_forward(re, im, &mut spec);
        spec
    }

    /// Forward transform of a torus polynomial (`u64` reinterpreted as centered `i64`).
    pub fn forward_torus(&self, coeffs: &[u64]) -> Fourier {
        self.forward(|i| (coeffs[i] as i64) as f64)
    }

    /// Allocation-free forward of gadget digits (integral values carried as f64) into
    /// split-format `spec_out` (length `2M`).
    pub fn forward_digits_into(&self, coeffs: &[f64], spec_out: &mut [f64]) {
        let mut sc = self.scratch.borrow_mut();
        let Scratch { re, im } = &mut *sc;
        #[cfg(target_arch = "wasm32")]
        {
            if self.m == 128 && coeffs.len() == 256 && spec_out.len() == 256 {
                // SAFETY: sizes checked; the generated straight-line kernel assumes M=128.
                unsafe {
                    let c: &[f64; 256] = &*(coeffs.as_ptr() as *const [f64; 256]);
                    let sp: &mut [f64; 256] = &mut *(spec_out.as_mut_ptr() as *mut [f64; 256]);
                    super::fft_gen::fwd128(c, sp);
                }
                return;
            }
        }
        simd::twist_pack_f64(coeffs, &self.twist_re, &self.twist_im, &self.bitrev, re, im, self.m);
        self.stages(re, im, true);
        self.untangle_forward(re, im, spec_out);
    }

    /// The even/odd negacyclic untangle: combine the half-size cyclic spectrum (SoA `re`/`im`)
    /// into the `M` negacyclic spectral coefficients, written split-format into `spec`.
    #[inline]
    fn untangle_forward(&self, re: &[f64], im: &[f64], spec: &mut [f64]) {
        let m = self.m;
        let (sre, sim) = spec.split_at_mut(m);
        simd::untangle(re, im, &self.omega_re, &self.omega_im, sre, sim, m);
    }

    /// Allocation-free inverse of split-format `spec` (length `2M`) into torus coefficients `out`.
    pub fn inverse_into(&self, spec: &[f64], out: &mut [u64]) {
        let m = self.m;
        let mut sc = self.scratch.borrow_mut();
        let Scratch { re, im } = &mut *sc;
        let (sre, sim) = spec.split_at(m);
        simd::omega_manip(sre, sim, &self.oih_re, &self.oih_im, &self.bitrev, re, im, m);
        self.stages(re, im, false);
        simd::untwist_reduce(re, im, &self.untwist_re, &self.untwist_im, out, m);
    }

    /// Like [`inverse_into`](Self::inverse_into) but **accumulates into the f64-domain
    /// accumulator**: `out[j] += coeff_j`, no mod-q reduce and no float→int conversion.
    pub fn inverse_add_into(&self, spec: &[f64], out: &mut [f64]) {
        let m = self.m;
        let mut sc = self.scratch.borrow_mut();
        let Scratch { re, im } = &mut *sc;
        #[cfg(target_arch = "wasm32")]
        {
            if m == 128 && spec.len() == 256 && out.len() == 512 {
                // SAFETY: sizes checked; the generated kernel assumes M=128 and an
                // [−acc | acc] extension component of 512 f64 (writes both copies).
                unsafe {
                    let sp: &[f64; 256] = &*(spec.as_ptr() as *const [f64; 256]);
                    let o: &mut [f64; 512] = &mut *(out.as_mut_ptr() as *mut [f64; 512]);
                    super::fft_gen::inv_add128(sp, o);
                }
                return;
            }
        }
        let (sre, sim) = spec.split_at(m);
        simd::omega_manip(sre, sim, &self.oih_re, &self.oih_im, &self.bitrev, re, im, m);
        self.stages(re, im, false);
        simd::untwist_add(re, im, &self.untwist_re, &self.untwist_im, out, m);
    }

    /// Inverse of a spectrum back to torus coefficients (allocating; for key generation).
    pub fn inverse_to_torus(&self, spec: Fourier, out: &mut [u64]) {
        self.inverse_into(&spec, out);
    }
}

/// In place, `acc += a · b`: split-format complex pointwise multiply-accumulate over a spectrum
/// (all length `2M`, `[re(M) | im(M)]`). The hot loop of the GGSW external product (called
/// `(k+1)²·ℓ` times per CMux); hand-vectorized (NEON / AVX2+FMA / scalar).
#[inline]
pub fn fma(acc: &mut [f64], a: &[f64], b: &[f64]) {
    let m = acc.len() / 2;
    let (a_re, a_im) = a.split_at(m);
    let (b_re, b_im) = b.split_at(m);
    let (acc_re, acc_im) = acc.split_at_mut(m);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; all slices have length m.
        unsafe { fma_neon(acc_re, acc_im, a_re, a_im, b_re, b_im, m) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { fma_avx(acc_re, acc_im, a_re, a_im, b_re, b_im, m) };
            return;
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: the crate is always built with +simd128 (.cargo/config.toml).
        unsafe { fma_wasm(acc_re, acc_im, a_re, a_im, b_re, b_im, m) };
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..m {
        acc_re[i] += a_re[i] * b_re[i] - a_im[i] * b_im[i];
        acc_im[i] += a_re[i] * b_im[i] + a_im[i] * b_re[i];
    }
}

/// Native threaded-rotation MAC: all seven `(spec, row)` products of one output column
/// accumulated in registers per element, in the given pair order — element-wise the
/// exact FP sequence of seven chained [`fma`] calls onto a zeroed accumulator, so the
/// results are bit-identical while the accumulator column is loaded/stored once
/// instead of seven times. `acc` is OVERWRITTEN (chain starts at 0).
#[cfg(not(target_arch = "wasm32"))]
pub fn fma7_set(acc: &mut [f64], srcs: &[(*const f64, *const f64)], overwrite: bool) {
    let m = acc.len() / 2;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON baseline on aarch64; all pointers reference 2m-length buffers.
        unsafe { fma7_neon(acc, srcs, m, overwrite) };
        return;
    }
    #[allow(unreachable_code)]
    {
        let (ar, ai) = acc.split_at_mut(m);
        for j in 0..m {
            let mut cr = if overwrite { 0.0f64 } else { ar[j] };
            let mut ci = if overwrite { 0.0f64 } else { ai[j] };
            for &(s, r) in srcs {
                // SAFETY: caller guarantees 2m-length buffers.
                let (xr, xi) = unsafe { (*s.add(j), *s.add(m + j)) };
                let (yr, yi) = unsafe { (*r.add(j), *r.add(m + j)) };
                cr = xi.mul_add(-yi, xr.mul_add(yr, cr));
                ci = xi.mul_add(yr, xr.mul_add(yi, ci));
            }
            ar[j] = cr;
            ai[j] = ci;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fma7_neon(acc: &mut [f64], srcs: &[(*const f64, *const f64)], m: usize, overwrite: bool) {
    use std::arch::aarch64::*;
    let ap = acc.as_mut_ptr();
    // four independent chains (4 bins, re+im) per pass: ILP across the deep
    // fma dependency chains. Split calls (prefix overwrite + suffix accumulate)
    // produce bit-identical results to one fused chain: the memory round-trip
    // between them is exact.
    let mut o = 0usize;
    while o + 4 <= m {
        let (mut ar0, mut ar1, mut ai0, mut ai1);
        if overwrite {
            ar0 = vdupq_n_f64(0.0);
            ar1 = vdupq_n_f64(0.0);
            ai0 = vdupq_n_f64(0.0);
            ai1 = vdupq_n_f64(0.0);
        } else {
            ar0 = vld1q_f64(ap.add(o));
            ar1 = vld1q_f64(ap.add(o + 2));
            ai0 = vld1q_f64(ap.add(m + o));
            ai1 = vld1q_f64(ap.add(m + o + 2));
        }
        for &(s, r) in srcs {
            let xr0 = vld1q_f64(s.add(o));
            let xr1 = vld1q_f64(s.add(o + 2));
            let xi0 = vld1q_f64(s.add(m + o));
            let xi1 = vld1q_f64(s.add(m + o + 2));
            let yr0 = vld1q_f64(r.add(o));
            let yr1 = vld1q_f64(r.add(o + 2));
            let yi0 = vld1q_f64(r.add(m + o));
            let yi1 = vld1q_f64(r.add(m + o + 2));
            ar0 = vfmaq_f64(ar0, xr0, yr0);
            ar0 = vfmsq_f64(ar0, xi0, yi0);
            ar1 = vfmaq_f64(ar1, xr1, yr1);
            ar1 = vfmsq_f64(ar1, xi1, yi1);
            ai0 = vfmaq_f64(ai0, xr0, yi0);
            ai0 = vfmaq_f64(ai0, xi0, yr0);
            ai1 = vfmaq_f64(ai1, xr1, yi1);
            ai1 = vfmaq_f64(ai1, xi1, yr1);
        }
        vst1q_f64(ap.add(o), ar0);
        vst1q_f64(ap.add(o + 2), ar1);
        vst1q_f64(ap.add(m + o), ai0);
        vst1q_f64(ap.add(m + o + 2), ai1);
        o += 4;
    }
    while o < m {
        let mut cr = if overwrite { 0.0f64 } else { *ap.add(o) };
        let mut ci = if overwrite { 0.0f64 } else { *ap.add(m + o) };
        for &(s, r) in srcs {
            let (xr, xi) = (*s.add(o), *s.add(m + o));
            let (yr, yi) = (*r.add(o), *r.add(m + o));
            cr = xi.mul_add(-yi, xr.mul_add(yr, cr));
            ci = xi.mul_add(yr, xr.mul_add(yi, ci));
        }
        *ap.add(o) = cr;
        *ap.add(m + o) = ci;
        o += 1;
    }
}

/// simd128 MAC for the **scored wasm build** (no fused multiply-add in baseline simd128,
/// so `acc ± x·y` is an explicit mul then add/sub — deterministic on every engine, unlike
/// relaxed-simd).
#[cfg(target_arch = "wasm32")]
unsafe fn fma_wasm(ar: &mut [f64], ai: &mut [f64], xr: &[f64], xi: &[f64], yr: &[f64], yi: &[f64], m: usize) {
    use core::arch::wasm32::*;
    let chunks = m / 2;
    for c in 0..chunks {
        let o = c * 2;
        let xrv = v128_load(xr.as_ptr().add(o) as *const v128);
        let xiv = v128_load(xi.as_ptr().add(o) as *const v128);
        let yrv = v128_load(yr.as_ptr().add(o) as *const v128);
        let yiv = v128_load(yi.as_ptr().add(o) as *const v128);
        let mut accr = v128_load(ar.as_ptr().add(o) as *const v128);
        accr = f64x2_add(accr, f64x2_mul(xrv, yrv));
        accr = f64x2_sub(accr, f64x2_mul(xiv, yiv));
        v128_store(ar.as_mut_ptr().add(o) as *mut v128, accr);
        let mut acci = v128_load(ai.as_ptr().add(o) as *const v128);
        acci = f64x2_add(acci, f64x2_mul(xrv, yiv));
        acci = f64x2_add(acci, f64x2_mul(xiv, yrv));
        v128_store(ai.as_mut_ptr().add(o) as *mut v128, acci);
    }
    for i in chunks * 2..m {
        ar[i] += xr[i] * yr[i] - xi[i] * yi[i];
        ai[i] += xr[i] * yi[i] + xi[i] * yr[i];
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fma_neon(ar: &mut [f64], ai: &mut [f64], xr: &[f64], xi: &[f64], yr: &[f64], yi: &[f64], m: usize) {
    use std::arch::aarch64::*;
    let chunks = m / 2;
    for c in 0..chunks {
        let o = c * 2;
        let (xrv, xiv) = (vld1q_f64(xr.as_ptr().add(o)), vld1q_f64(xi.as_ptr().add(o)));
        let (yrv, yiv) = (vld1q_f64(yr.as_ptr().add(o)), vld1q_f64(yi.as_ptr().add(o)));
        // acc_re += xr*yr − xi*yi
        let mut accr = vld1q_f64(ar.as_ptr().add(o));
        accr = vfmaq_f64(accr, xrv, yrv);
        accr = vfmsq_f64(accr, xiv, yiv);
        vst1q_f64(ar.as_mut_ptr().add(o), accr);
        // acc_im += xr*yi + xi*yr
        let mut acci = vld1q_f64(ai.as_ptr().add(o));
        acci = vfmaq_f64(acci, xrv, yiv);
        acci = vfmaq_f64(acci, xiv, yrv);
        vst1q_f64(ai.as_mut_ptr().add(o), acci);
    }
    for i in chunks * 2..m {
        ar[i] += xr[i] * yr[i] - xi[i] * yi[i];
        ai[i] += xr[i] * yi[i] + xi[i] * yr[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fma_avx(ar: &mut [f64], ai: &mut [f64], xr: &[f64], xi: &[f64], yr: &[f64], yi: &[f64], m: usize) {
    use std::arch::x86_64::*;
    let chunks = m / 4;
    for c in 0..chunks {
        let o = c * 4;
        let (xrv, xiv) = (_mm256_loadu_pd(xr.as_ptr().add(o)), _mm256_loadu_pd(xi.as_ptr().add(o)));
        let (yrv, yiv) = (_mm256_loadu_pd(yr.as_ptr().add(o)), _mm256_loadu_pd(yi.as_ptr().add(o)));
        let mut accr = _mm256_loadu_pd(ar.as_ptr().add(o));
        accr = _mm256_fmadd_pd(xrv, yrv, accr);
        accr = _mm256_fnmadd_pd(xiv, yiv, accr); // accr − xi*yi
        _mm256_storeu_pd(ar.as_mut_ptr().add(o), accr);
        let mut acci = _mm256_loadu_pd(ai.as_ptr().add(o));
        acci = _mm256_fmadd_pd(xrv, yiv, acci);
        acci = _mm256_fmadd_pd(xiv, yrv, acci);
        _mm256_storeu_pd(ai.as_mut_ptr().add(o), acci);
    }
    for i in chunks * 4..m {
        ar[i] += xr[i] * yr[i] - xi[i] * yi[i];
        ai[i] += xr[i] * yi[i] + xi[i] * yr[i];
    }
}

/// SIMD butterfly kernels (split format, unit-stride twiddles). `butterfly4` is one fused
/// radix-4 stage over a `4·h` block (quad stride `h`); `butterfly2` is one radix-2 stage.
/// Both dispatch to NEON (aarch64) / AVX2+FMA (x86_64), else an auto-vectorized scalar form.
mod simd {
    /// Twist-pack the forward input from f64 digits: deinterleave even/odd, multiply by
    /// the negacyclic twist `(tr,ti)`, and scatter to bit-reversed positions. No int→float
    /// conversion — digits are already (integral) f64.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn twist_pack_f64(coeffs: &[f64], tr: &[f64], ti: &[f64], bitrev: &[u32], re: &mut [f64], im: &mut [f64], m: usize) {
        #[cfg(target_arch = "aarch64")]
        {
            if m >= 2 {
                unsafe { neon_twist_pack_f64(coeffs, tr, ti, bitrev, re, im, m) };
                return;
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            if m >= 2 {
                unsafe { wasm_twist_pack_f64(coeffs, tr, ti, bitrev, re, im, m) };
                return;
            }
        }
        #[allow(unreachable_code)]
        for j in 0..m {
            let cr = coeffs[2 * j];
            let ci = coeffs[2 * j + 1];
            let r = bitrev[j] as usize;
            re[r] = cr * tr[j] - ci * ti[j];
            im[r] = cr * ti[j] + ci * tr[j];
        }
    }

    /// NEON twist-pack over f64 digits: `vld2q_f64` deinterleave, cmul, bit-reversed
    /// lane-extract scatter.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn neon_twist_pack_f64(coeffs: &[f64], tr: &[f64], ti: &[f64], bitrev: &[u32], re: &mut [f64], im: &mut [f64], m: usize) {
        use std::arch::aarch64::*;
        let cp = coeffs.as_ptr();
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let chunks = m / 2;
        for c in 0..chunks {
            let o = c * 2;
            let v = vld2q_f64(cp.add(2 * o)); // .0 = evens, .1 = odds
            let (cr, ci) = (v.0, v.1);
            let trv = vld1q_f64(tr.as_ptr().add(o));
            let tiv = vld1q_f64(ti.as_ptr().add(o));
            let pr = vfmsq_f64(vmulq_f64(cr, trv), ci, tiv);
            let pi = vfmaq_f64(vmulq_f64(cr, tiv), ci, trv);
            let r0 = *bitrev.get_unchecked(o) as usize;
            let r1 = *bitrev.get_unchecked(o + 1) as usize;
            *rp.add(r0) = vgetq_lane_f64::<0>(pr);
            *rp.add(r1) = vgetq_lane_f64::<1>(pr);
            *ip.add(r0) = vgetq_lane_f64::<0>(pi);
            *ip.add(r1) = vgetq_lane_f64::<1>(pi);
        }
        for j in chunks * 2..m {
            let cr = coeffs[2 * j];
            let ci = coeffs[2 * j + 1];
            let r = bitrev[j] as usize;
            re[r] = cr * tr[j] - ci * ti[j];
            im[r] = cr * ti[j] + ci * tr[j];
        }
    }

    /// simd128 twist-pack over f64 digits (no conversion, shuffle-deinterleave only).
    #[cfg(target_arch = "wasm32")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn wasm_twist_pack_f64(coeffs: &[f64], tr: &[f64], ti: &[f64], bitrev: &[u32], re: &mut [f64], im: &mut [f64], m: usize) {
        use core::arch::wasm32::*;
        let cp = coeffs.as_ptr();
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let chunks = m / 2;
        for c in 0..chunks {
            let o = c * 2;
            let v0 = v128_load(cp.add(2 * o) as *const v128); // {c[2o],   c[2o+1]}
            let v1 = v128_load(cp.add(2 * o + 2) as *const v128); // {c[2o+2], c[2o+3]}
            let cr = i64x2_shuffle::<0, 2>(v0, v1);
            let ci = i64x2_shuffle::<1, 3>(v0, v1);
            let trv = v128_load(tr.as_ptr().add(o) as *const v128);
            let tiv = v128_load(ti.as_ptr().add(o) as *const v128);
            let pr = f64x2_sub(f64x2_mul(cr, trv), f64x2_mul(ci, tiv));
            let pi = f64x2_add(f64x2_mul(cr, tiv), f64x2_mul(ci, trv));
            let r0 = *bitrev.get_unchecked(o) as usize;
            let r1 = *bitrev.get_unchecked(o + 1) as usize;
            *rp.add(r0) = f64x2_extract_lane::<0>(pr);
            *rp.add(r1) = f64x2_extract_lane::<1>(pr);
            *ip.add(r0) = f64x2_extract_lane::<0>(pi);
            *ip.add(r1) = f64x2_extract_lane::<1>(pi);
        }
        for j in chunks * 2..m {
            let cr = coeffs[2 * j];
            let ci = coeffs[2 * j + 1];
            let r = bitrev[j] as usize;
            re[r] = cr * tr[j] - ci * ti[j];
            im[r] = cr * ti[j] + ci * tr[j];
        }
    }

    /// Inverse omega-manip (input pass): `e = ½(s_k + conj s_{m−1−k})`, `o = (s_k − conj s_{m−1−k})·(½/ω_k)`,
    /// then `buf[bitrev[k]] = (e.re − o.im, e.im + o.re)`. Reversed-lane read of `s_{m−1−k}` (vext) +
    /// bit-reversed scatter-store (lane extract). NEON; scalar elsewhere.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn omega_manip(sre: &[f64], sim: &[f64], or: &[f64], oi: &[f64], bitrev: &[u32], re: &mut [f64], im: &mut [f64], m: usize) {
        #[cfg(target_arch = "aarch64")]
        {
            if m >= 2 {
                unsafe { neon_omega_manip(sre, sim, or, oi, bitrev, re, im, m) };
                return;
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            if m >= 2 {
                unsafe { wasm_omega_manip(sre, sim, or, oi, bitrev, re, im, m) };
                return;
            }
        }
        #[allow(unreachable_code)]
        for k in 0..m {
            let km = m - 1 - k;
            let (skr, ski) = (sre[k], sim[k]);
            let (smr, smi) = (sre[km], -sim[km]);
            let (er, ei) = (0.5 * (skr + smr), 0.5 * (ski + smi));
            let (dr, di) = (skr - smr, ski - smi);
            let orr = dr * or[k] - di * oi[k];
            let oii = dr * oi[k] + di * or[k];
            let r = bitrev[k] as usize;
            re[r] = er - oii;
            im[r] = ei + orr;
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn neon_omega_manip(sre: &[f64], sim: &[f64], or: &[f64], oi: &[f64], bitrev: &[u32], re: &mut [f64], im: &mut [f64], m: usize) {
        use std::arch::aarch64::*;
        let half = vdupq_n_f64(0.5);
        let (sp, sip) = (sre.as_ptr(), sim.as_ptr());
        let (rp, ip) = (re.as_mut_ptr(), im.as_mut_ptr());
        let chunks = m / 2;
        for c in 0..chunks {
            let o = c * 2;
            let skr = vld1q_f64(sp.add(o));
            let ski = vld1q_f64(sip.add(o));
            let rr = vld1q_f64(sp.add(m - 2 - o));
            let ri = vld1q_f64(sip.add(m - 2 - o));
            let smr = vextq_f64::<1>(rr, rr); // s_{m−1−k}.re
            let smi = vnegq_f64(vextq_f64::<1>(ri, ri)); // conj ⇒ negate im
            let er = vmulq_f64(vaddq_f64(skr, smr), half);
            let ei = vmulq_f64(vaddq_f64(ski, smi), half);
            let dr = vsubq_f64(skr, smr);
            let di = vsubq_f64(ski, smi);
            let orv = vld1q_f64(or.as_ptr().add(o));
            let oiv = vld1q_f64(oi.as_ptr().add(o));
            let orr = vfmsq_f64(vmulq_f64(dr, orv), di, oiv); // dr·or − di·oi
            let oii = vfmaq_f64(vmulq_f64(dr, oiv), di, orv); // dr·oi + di·or
            let outr = vsubq_f64(er, oii); // e.re − o.im
            let outi = vaddq_f64(ei, orr); // e.im + o.re
            let r0 = *bitrev.get_unchecked(o) as usize;
            let r1 = *bitrev.get_unchecked(o + 1) as usize;
            *rp.add(r0) = vgetq_lane_f64::<0>(outr);
            *rp.add(r1) = vgetq_lane_f64::<1>(outr);
            *ip.add(r0) = vgetq_lane_f64::<0>(outi);
            *ip.add(r1) = vgetq_lane_f64::<1>(outi);
        }
        for k in chunks * 2..m {
            let km = m - 1 - k;
            let (skr, ski) = (sre[k], sim[k]);
            let (smr, smi) = (sre[km], -sim[km]);
            let (er, ei) = (0.5 * (skr + smr), 0.5 * (ski + smi));
            let (dr, di) = (skr - smr, ski - smi);
            let orr = dr * or[k] - di * oi[k];
            let oii = dr * oi[k] + di * or[k];
            let r = bitrev[k] as usize;
            re[r] = er - oii;
            im[r] = ei + orr;
        }
    }

    /// simd128 inverse omega-manip: reversed-lane reads via `i64x2_shuffle::<1,0>`,
    /// bit-reversed scatter via lane-extract stores.
    #[cfg(target_arch = "wasm32")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn wasm_omega_manip(sre: &[f64], sim: &[f64], or: &[f64], oi: &[f64], bitrev: &[u32], re: &mut [f64], im: &mut [f64], m: usize) {
        use core::arch::wasm32::*;
        let half = f64x2_splat(0.5);
        let (sp, sip) = (sre.as_ptr(), sim.as_ptr());
        let (rp, ip) = (re.as_mut_ptr(), im.as_mut_ptr());
        let chunks = m / 2;
        for c in 0..chunks {
            let o = c * 2;
            let skr = v128_load(sp.add(o) as *const v128);
            let ski = v128_load(sip.add(o) as *const v128);
            let rr = v128_load(sp.add(m - 2 - o) as *const v128);
            let ri = v128_load(sip.add(m - 2 - o) as *const v128);
            let smr = i64x2_shuffle::<1, 0>(rr, rr); // s_{m−1−k}.re
            let smi = f64x2_neg(i64x2_shuffle::<1, 0>(ri, ri)); // conj ⇒ negate im
            let er = f64x2_mul(f64x2_add(skr, smr), half);
            let ei = f64x2_mul(f64x2_add(ski, smi), half);
            let dr = f64x2_sub(skr, smr);
            let di = f64x2_sub(ski, smi);
            let orv = v128_load(or.as_ptr().add(o) as *const v128);
            let oiv = v128_load(oi.as_ptr().add(o) as *const v128);
            let orr = f64x2_sub(f64x2_mul(dr, orv), f64x2_mul(di, oiv)); // dr·or − di·oi
            let oii = f64x2_add(f64x2_mul(dr, oiv), f64x2_mul(di, orv)); // dr·oi + di·or
            let outr = f64x2_sub(er, oii); // e.re − o.im
            let outi = f64x2_add(ei, orr); // e.im + o.re
            let r0 = *bitrev.get_unchecked(o) as usize;
            let r1 = *bitrev.get_unchecked(o + 1) as usize;
            *rp.add(r0) = f64x2_extract_lane::<0>(outr);
            *rp.add(r1) = f64x2_extract_lane::<1>(outr);
            *ip.add(r0) = f64x2_extract_lane::<0>(outi);
            *ip.add(r1) = f64x2_extract_lane::<1>(outi);
        }
        for k in chunks * 2..m {
            let km = m - 1 - k;
            let (skr, ski) = (sre[k], sim[k]);
            let (smr, smi) = (sre[km], -sim[km]);
            let (er, ei) = (0.5 * (skr + smr), 0.5 * (ski + smi));
            let (dr, di) = (skr - smr, ski - smi);
            let orr = dr * or[k] - di * oi[k];
            let oii = dr * oi[k] + di * or[k];
            let r = bitrev[k] as usize;
            re[r] = er - oii;
            im[r] = ei + orr;
        }
    }

    /// Negacyclic untangle: `spec[k] = ½(c_k + conj c_{m−1−k}) + ω_k·(−½i)(c_k − conj c_{m−1−k})`.
    /// SIMD via a reversed-lane (`vext`) load of `c_{m−1−k}` + sequential store (NEON; scalar else).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn untangle(re: &[f64], im: &[f64], wr: &[f64], wi: &[f64], sre: &mut [f64], sim: &mut [f64], m: usize) {
        #[cfg(target_arch = "aarch64")]
        {
            if m >= 2 {
                unsafe { neon_untangle(re, im, wr, wi, sre, sim, m) };
                return;
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            if m >= 2 {
                unsafe { wasm_untangle(re, im, wr, wi, sre, sim, m) };
                return;
            }
        }
        #[allow(unreachable_code)]
        for k in 0..m {
            let km = m - 1 - k;
            let (ckr, cki) = (re[k], im[k]);
            let (ccr, cci) = (re[km], -im[km]);
            let (er, ei) = (0.5 * (ckr + ccr), 0.5 * (cki + cci));
            let (dr, di) = (ckr - ccr, cki - cci);
            let (tr, ti) = (0.5 * di, -0.5 * dr);
            sre[k] = er + (wr[k] * tr - wi[k] * ti);
            sim[k] = ei + (wr[k] * ti + wi[k] * tr);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn neon_untangle(re: &[f64], im: &[f64], wr: &[f64], wi: &[f64], sre: &mut [f64], sim: &mut [f64], m: usize) {
        use std::arch::aarch64::*;
        let half = vdupq_n_f64(0.5);
        let nhalf = vdupq_n_f64(-0.5);
        let (rp, ip) = (re.as_ptr(), im.as_ptr());
        let chunks = m / 2;
        for c in 0..chunks {
            let o = c * 2;
            let ckr = vld1q_f64(rp.add(o));
            let cki = vld1q_f64(ip.add(o));
            let rr = vld1q_f64(rp.add(m - 2 - o));
            let ri = vld1q_f64(ip.add(m - 2 - o));
            let ccr = vextq_f64::<1>(rr, rr); // [re[m−1−o], re[m−2−o]]
            let cci = vnegq_f64(vextq_f64::<1>(ri, ri));
            let er = vmulq_f64(vaddq_f64(ckr, ccr), half);
            let ei = vmulq_f64(vaddq_f64(cki, cci), half);
            let dr = vsubq_f64(ckr, ccr);
            let di = vsubq_f64(cki, cci);
            let tr = vmulq_f64(di, half);
            let ti = vmulq_f64(dr, nhalf);
            let wrv = vld1q_f64(wr.as_ptr().add(o));
            let wiv = vld1q_f64(wi.as_ptr().add(o));
            let pr = vfmsq_f64(vmulq_f64(wrv, tr), wiv, ti);
            let pi = vfmaq_f64(vmulq_f64(wrv, ti), wiv, tr);
            vst1q_f64(sre.as_mut_ptr().add(o), vaddq_f64(er, pr));
            vst1q_f64(sim.as_mut_ptr().add(o), vaddq_f64(ei, pi));
        }
        for k in chunks * 2..m {
            let km = m - 1 - k;
            let (ckr, cki) = (re[k], im[k]);
            let (ccr, cci) = (re[km], -im[km]);
            let (er, ei) = (0.5 * (ckr + ccr), 0.5 * (cki + cci));
            let (dr, di) = (ckr - ccr, cki - cci);
            let (tr, ti) = (0.5 * di, -0.5 * dr);
            sre[k] = er + (wr[k] * tr - wi[k] * ti);
            sim[k] = ei + (wr[k] * ti + wi[k] * tr);
        }
    }

    /// simd128 untangle: reversed-lane reads, sequential v128 stores.
    #[cfg(target_arch = "wasm32")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn wasm_untangle(re: &[f64], im: &[f64], wr: &[f64], wi: &[f64], sre: &mut [f64], sim: &mut [f64], m: usize) {
        use core::arch::wasm32::*;
        let half = f64x2_splat(0.5);
        let nhalf = f64x2_splat(-0.5);
        let (rp, ip) = (re.as_ptr(), im.as_ptr());
        let chunks = m / 2;
        for c in 0..chunks {
            let o = c * 2;
            let ckr = v128_load(rp.add(o) as *const v128);
            let cki = v128_load(ip.add(o) as *const v128);
            let rr = v128_load(rp.add(m - 2 - o) as *const v128);
            let ri = v128_load(ip.add(m - 2 - o) as *const v128);
            let ccr = i64x2_shuffle::<1, 0>(rr, rr); // [re[m−1−o], re[m−2−o]]
            let cci = f64x2_neg(i64x2_shuffle::<1, 0>(ri, ri));
            let er = f64x2_mul(f64x2_add(ckr, ccr), half);
            let ei = f64x2_mul(f64x2_add(cki, cci), half);
            let dr = f64x2_sub(ckr, ccr);
            let di = f64x2_sub(cki, cci);
            let tr = f64x2_mul(di, half);
            let ti = f64x2_mul(dr, nhalf);
            let wrv = v128_load(wr.as_ptr().add(o) as *const v128);
            let wiv = v128_load(wi.as_ptr().add(o) as *const v128);
            let pr = f64x2_sub(f64x2_mul(wrv, tr), f64x2_mul(wiv, ti));
            let pi = f64x2_add(f64x2_mul(wrv, ti), f64x2_mul(wiv, tr));
            v128_store(sre.as_mut_ptr().add(o) as *mut v128, f64x2_add(er, pr));
            v128_store(sim.as_mut_ptr().add(o) as *mut v128, f64x2_add(ei, pi));
        }
        for k in chunks * 2..m {
            let km = m - 1 - k;
            let (ckr, cki) = (re[k], im[k]);
            let (ccr, cci) = (re[km], -im[km]);
            let (er, ei) = (0.5 * (ckr + ccr), 0.5 * (cki + cci));
            let (dr, di) = (ckr - ccr, cki - cci);
            let (tr, ti) = (0.5 * di, -0.5 * dr);
            sre[k] = er + (wr[k] * tr - wi[k] * ti);
            sim[k] = ei + (wr[k] * ti + wi[k] * tr);
        }
    }

    /// `out[2j] = reduce(re[j]·ur − im[j]·ui)`, `out[2j+1] = reduce(re[j]·ui + im[j]·ur)`, where
    /// `reduce(v) = round(v) mod 2^64` (the q=2^64 float→torus map: `v − round(v·2⁻⁶⁴)·2⁶⁴`, then
    /// round to i64). The untwist complex-multiply + reduce, vectorized (NEON; scalar elsewhere).
    #[inline]
    pub fn untwist_reduce(re: &[f64], im: &[f64], ur: &[f64], ui: &[f64], out: &mut [u64], m: usize) {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { neon_untwist_reduce(re, im, ur, ui, out, m) };
            return;
        }
        #[cfg(target_arch = "wasm32")]
        {
            if m >= 2 {
                unsafe { wasm_untwist_reduce::<false>(re, im, ur, ui, out, m) };
                return;
            }
        }
        #[allow(unreachable_code)]
        {
            let two64 = 2.0f64.powi(64);
            let inv = 2.0f64.powi(-64);
            // ties-even rounding: one instruction on every target (f64.nearest / roundsd /
            // frintn), and identical to the NEON kernel's vrndnq semantics.
            let reduce = |v: f64| -> u64 {
                let r = v - (v * inv).round_ties_even() * two64;
                r.round_ties_even() as i64 as u64
            };
            for j in 0..m {
                let cr = re[j] * ur[j] - im[j] * ui[j];
                let ci = re[j] * ui[j] + im[j] * ur[j];
                out[2 * j] = reduce(cr);
                out[2 * j + 1] = reduce(ci);
            }
        }
    }

    /// simd128 untwist + mod-q reduce; `ADD` selects accumulate-into-out. The complex
    /// multiply and both roundings (`f64x2_nearest`) are vector; the final f64→i64 convert
    /// has no i64x2 instruction in baseline simd128, so it is two lane extracts.
    #[cfg(target_arch = "wasm32")]
    unsafe fn wasm_untwist_reduce<const ADD: bool>(
        re: &[f64],
        im: &[f64],
        ur: &[f64],
        ui: &[f64],
        out: &mut [u64],
        m: usize,
    ) {
        use core::arch::wasm32::*;
        let two64 = f64x2_splat(2.0f64.powi(64));
        let inv = f64x2_splat(2.0f64.powi(-64));
        macro_rules! reduce {
            ($v:expr) => {{
                let q = f64x2_nearest(f64x2_mul($v, inv)); // round(v / 2^64)
                f64x2_nearest(f64x2_sub($v, f64x2_mul(q, two64))) // v − q·2^64, to integer
            }};
        }
        let (rp, ip) = (re.as_ptr(), im.as_ptr());
        let (urp, uip) = (ur.as_ptr(), ui.as_ptr());
        let op = out.as_mut_ptr();
        let chunks = m / 2;
        for c in 0..chunks {
            let o = c * 2;
            let rv = v128_load(rp.add(o) as *const v128);
            let iv = v128_load(ip.add(o) as *const v128);
            let urv = v128_load(urp.add(o) as *const v128);
            let uiv = v128_load(uip.add(o) as *const v128);
            let cr = reduce!(f64x2_sub(f64x2_mul(rv, urv), f64x2_mul(iv, uiv)));
            let ci = reduce!(f64x2_add(f64x2_mul(rv, uiv), f64x2_mul(iv, urv)));
            let cr0 = f64x2_extract_lane::<0>(cr) as i64 as u64;
            let cr1 = f64x2_extract_lane::<1>(cr) as i64 as u64;
            let ci0 = f64x2_extract_lane::<0>(ci) as i64 as u64;
            let ci1 = f64x2_extract_lane::<1>(ci) as i64 as u64;
            if ADD {
                *op.add(2 * o) = (*op.add(2 * o)).wrapping_add(cr0);
                *op.add(2 * o + 1) = (*op.add(2 * o + 1)).wrapping_add(ci0);
                *op.add(2 * o + 2) = (*op.add(2 * o + 2)).wrapping_add(cr1);
                *op.add(2 * o + 3) = (*op.add(2 * o + 3)).wrapping_add(ci1);
            } else {
                *op.add(2 * o) = cr0;
                *op.add(2 * o + 1) = ci0;
                *op.add(2 * o + 2) = cr1;
                *op.add(2 * o + 3) = ci1;
            }
        }
        let two64s = 2.0f64.powi(64);
        let invs = 2.0f64.powi(-64);
        for j in chunks * 2..m {
            let cr = re[j] * ur[j] - im[j] * ui[j];
            let ci = re[j] * ui[j] + im[j] * ur[j];
            let red = |v: f64| (v - (v * invs).round_ties_even() * two64s).round_ties_even() as i64 as u64;
            if ADD {
                out[2 * j] = out[2 * j].wrapping_add(red(cr));
                out[2 * j + 1] = out[2 * j + 1].wrapping_add(red(ci));
            } else {
                out[2 * j] = red(cr);
                out[2 * j + 1] = red(ci);
            }
        }
    }

    /// Untwist complex-multiply, then **f64-accumulate** into the f64-domain accumulator:
    /// `out[2j] += re', out[2j+1] += im'` — no mod-q reduce, no conversion.
    #[inline]
    pub fn untwist_add(re: &[f64], im: &[f64], ur: &[f64], ui: &[f64], out: &mut [f64], m: usize) {
        #[cfg(target_arch = "aarch64")]
        {
            if m >= 2 {
                unsafe { neon_untwist_add(re, im, ur, ui, out, m) };
                return;
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            if m >= 2 {
                unsafe { wasm_untwist_add(re, im, ur, ui, out, m) };
                return;
            }
        }
        #[allow(unreachable_code)]
        for j in 0..m {
            let cr = re[j] * ur[j] - im[j] * ui[j];
            let ci = re[j] * ui[j] + im[j] * ur[j];
            out[2 * j] += cr;
            out[2 * j + 1] += ci;
        }
    }

    /// NEON untwist + f64 accumulate: cmul then `vld2q`/`vst2q` interleaved accumulate.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn neon_untwist_add(re: &[f64], im: &[f64], ur: &[f64], ui: &[f64], out: &mut [f64], m: usize) {
        use std::arch::aarch64::*;
        let (rp, ip) = (re.as_ptr(), im.as_ptr());
        let (urp, uip) = (ur.as_ptr(), ui.as_ptr());
        let op = out.as_mut_ptr();
        let chunks = m / 2;
        for c in 0..chunks {
            let o = c * 2;
            let rv = vld1q_f64(rp.add(o));
            let iv = vld1q_f64(ip.add(o));
            let urv = vld1q_f64(urp.add(o));
            let uiv = vld1q_f64(uip.add(o));
            let cr = vfmsq_f64(vmulq_f64(rv, urv), iv, uiv);
            let ci = vfmaq_f64(vmulq_f64(rv, uiv), iv, urv);
            let cur = vld2q_f64(op.add(2 * o));
            let sum = float64x2x2_t(vaddq_f64(cur.0, cr), vaddq_f64(cur.1, ci));
            vst2q_f64(op.add(2 * o), sum);
        }
        for j in chunks * 2..m {
            let cr = re[j] * ur[j] - im[j] * ui[j];
            let ci = re[j] * ui[j] + im[j] * ur[j];
            out[2 * j] += cr;
            out[2 * j + 1] += ci;
        }
    }

    /// simd128 untwist + f64 accumulate: two spectral bins (four coefficients) per pass,
    /// pure vector ops end to end.
    #[cfg(target_arch = "wasm32")]
    unsafe fn wasm_untwist_add(re: &[f64], im: &[f64], ur: &[f64], ui: &[f64], out: &mut [f64], m: usize) {
        use core::arch::wasm32::*;
        let (rp, ip) = (re.as_ptr(), im.as_ptr());
        let (urp, uip) = (ur.as_ptr(), ui.as_ptr());
        let op = out.as_mut_ptr();
        let chunks = m / 2;
        for c in 0..chunks {
            let o = c * 2;
            let rv = v128_load(rp.add(o) as *const v128);
            let iv = v128_load(ip.add(o) as *const v128);
            let urv = v128_load(urp.add(o) as *const v128);
            let uiv = v128_load(uip.add(o) as *const v128);
            let cr = f64x2_sub(f64x2_mul(rv, urv), f64x2_mul(iv, uiv));
            let ci = f64x2_add(f64x2_mul(rv, uiv), f64x2_mul(iv, urv));
            // interleave back to coefficient order and accumulate
            let lo = i64x2_shuffle::<0, 2>(cr, ci);
            let hi = i64x2_shuffle::<1, 3>(cr, ci);
            let o0 = v128_load(op.add(2 * o) as *const v128);
            v128_store(op.add(2 * o) as *mut v128, f64x2_add(o0, lo));
            let o1 = v128_load(op.add(2 * o + 2) as *const v128);
            v128_store(op.add(2 * o + 2) as *mut v128, f64x2_add(o1, hi));
        }
        for j in chunks * 2..m {
            let cr = re[j] * ur[j] - im[j] * ui[j];
            let ci = re[j] * ui[j] + im[j] * ur[j];
            out[2 * j] += cr;
            out[2 * j + 1] += ci;
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn neon_untwist_reduce(
        re: &[f64],
        im: &[f64],
        ur: &[f64],
        ui: &[f64],
        out: &mut [u64],
        m: usize,
    ) {
        use std::arch::aarch64::*;
        let two64 = vdupq_n_f64(2.0f64.powi(64));
        let inv = vdupq_n_f64(2.0f64.powi(-64));
        macro_rules! reduce {
            ($v:expr) => {{
                let q = vrndnq_f64(vmulq_f64($v, inv)); // round(v / 2^64)
                let r = vfmsq_f64($v, q, two64); // v − q·2^64
                vreinterpretq_u64_s64(vcvtq_s64_f64(vrndnq_f64(r)))
            }};
        }
        let (rp, ip) = (re.as_ptr(), im.as_ptr());
        let (urp, uip) = (ur.as_ptr(), ui.as_ptr());
        let op = out.as_mut_ptr();
        let chunks = m / 2;
        for c in 0..chunks {
            let o = c * 2;
            let rv = vld1q_f64(rp.add(o));
            let iv = vld1q_f64(ip.add(o));
            let urv = vld1q_f64(urp.add(o));
            let uiv = vld1q_f64(uip.add(o));
            let cr = vfmsq_f64(vmulq_f64(rv, urv), iv, uiv);
            let ci = vfmaq_f64(vmulq_f64(rv, uiv), iv, urv);
            // interleaved store: out[2o]=cr0, out[2o+1]=ci0, out[2o+2]=cr1, out[2o+3]=ci1
            vst2q_u64(op.add(2 * o), uint64x2x2_t(reduce!(cr), reduce!(ci)));
        }
        let two64s = 2.0f64.powi(64);
        let invs = 2.0f64.powi(-64);
        for j in chunks * 2..m {
            let cr = re[j] * ur[j] - im[j] * ui[j];
            let ci = re[j] * ui[j] + im[j] * ur[j];
            let red = |v: f64| (v - (v * invs).round_ties_even() * two64s).round_ties_even() as i64 as u64;
            out[2 * j] = red(cr);
            out[2 * j + 1] = red(ci);
        }
    }

    /// The h=1 radix-4 stage over the whole array: every block is one quad `(a,b,c,d)` at
    /// consecutive indices with **unit twiddles**, so the butterfly is add/sub only:
    /// `a'=a+b, b'=a−b, c'=c+d, d'=c−d; out = [a'+c', b'∓i·d', a'−c', b'±i·d']`.
    /// NEON processes two blocks per iteration via stride-4 deinterleaved load/store
    /// (`vld4q_f64`), all vertical ops; scalar otherwise.
    #[inline]
    pub fn butterfly4_h1(re: &mut [f64], im: &mut [f64], m: usize, isign: f64) {
        #[cfg(target_arch = "aarch64")]
        {
            if m >= 8 {
                unsafe { neon4_h1(re, im, m, isign) };
                return;
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            if m >= 8 {
                unsafe { wasm4_h1(re, im, m, isign) };
                return;
            }
        }
        #[allow(unreachable_code)]
        {
            let mut base = 0;
            while base < m {
                quad_scalar(re, im, base, 1, 1.0, 0.0, 1.0, 0.0, isign);
                base += 4;
            }
        }
    }

    /// simd128 h=1 stage: two blocks per iteration. wasm has no stride-4 deinterleaving
    /// load, so the (a,b,c,d) quads of both blocks are gathered with four `i64x2_shuffle`s
    /// from four straight loads (and scattered back the same way) — still pure vertical
    /// arithmetic in between, add/sub only.
    #[cfg(target_arch = "wasm32")]
    unsafe fn wasm4_h1(re: &mut [f64], im: &mut [f64], m: usize, isign: f64) {
        use core::arch::wasm32::*;
        let sign = f64x2_splat(isign);
        let nsign = f64x2_splat(-isign);
        // deinterleave two consecutive quads {x0..x3},{x4..x7} into a={x0,x4} b={x1,x5} …
        #[inline(always)]
        unsafe fn quads(p: *mut f64, base: usize) -> (v128, v128, v128, v128) {
            let v0 = v128_load(p.add(base) as *const v128); // {x0,x1}
            let v1 = v128_load(p.add(base + 2) as *const v128); // {x2,x3}
            let v2 = v128_load(p.add(base + 4) as *const v128); // {x4,x5}
            let v3 = v128_load(p.add(base + 6) as *const v128); // {x6,x7}
            (
                i64x2_shuffle::<0, 2>(v0, v2),
                i64x2_shuffle::<1, 3>(v0, v2),
                i64x2_shuffle::<0, 2>(v1, v3),
                i64x2_shuffle::<1, 3>(v1, v3),
            )
        }
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let mut base = 0;
        while base + 8 <= m {
            let (ar, br, cr, dr) = quads(rp, base);
            let (ai, bi, ci, di) = quads(ip, base);
            let apr = f64x2_add(ar, br);
            let api = f64x2_add(ai, bi);
            let bpr = f64x2_sub(ar, br);
            let bpi = f64x2_sub(ai, bi);
            let cpr = f64x2_add(cr, dr);
            let cpi = f64x2_add(ci, di);
            let dpr = f64x2_sub(cr, dr);
            let dpi = f64x2_sub(ci, di);
            let fr = f64x2_mul(sign, dpi);
            let fi = f64x2_mul(nsign, dpr);
            let o0r = f64x2_add(apr, cpr);
            let o1r = f64x2_add(bpr, fr);
            let o2r = f64x2_sub(apr, cpr);
            let o3r = f64x2_sub(bpr, fr);
            let o0i = f64x2_add(api, cpi);
            let o1i = f64x2_add(bpi, fi);
            let o2i = f64x2_sub(api, cpi);
            let o3i = f64x2_sub(bpi, fi);
            // interleave back: {o0[0],o1[0]}, {o2[0],o3[0]}, {o0[1],o1[1]}, {o2[1],o3[1]}
            v128_store(rp.add(base) as *mut v128, i64x2_shuffle::<0, 2>(o0r, o1r));
            v128_store(rp.add(base + 2) as *mut v128, i64x2_shuffle::<0, 2>(o2r, o3r));
            v128_store(rp.add(base + 4) as *mut v128, i64x2_shuffle::<1, 3>(o0r, o1r));
            v128_store(rp.add(base + 6) as *mut v128, i64x2_shuffle::<1, 3>(o2r, o3r));
            v128_store(ip.add(base) as *mut v128, i64x2_shuffle::<0, 2>(o0i, o1i));
            v128_store(ip.add(base + 2) as *mut v128, i64x2_shuffle::<0, 2>(o2i, o3i));
            v128_store(ip.add(base + 4) as *mut v128, i64x2_shuffle::<1, 3>(o0i, o1i));
            v128_store(ip.add(base + 6) as *mut v128, i64x2_shuffle::<1, 3>(o2i, o3i));
            base += 8;
        }
        while base < m {
            quad_scalar(re, im, base, 1, 1.0, 0.0, 1.0, 0.0, isign);
            base += 4;
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn neon4_h1(re: &mut [f64], im: &mut [f64], m: usize, isign: f64) {
        use std::arch::aarch64::*;
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let sign = vdupq_n_f64(isign);
        let nsign = vdupq_n_f64(-isign);
        let mut base = 0;
        while base + 8 <= m {
            // two quads per iteration: lanes are (block0, block1)
            let r = vld4q_f64(rp.add(base)); // r.0={a0r,a1r} r.1={b0r,b1r} r.2={c..} r.3={d..}
            let i = vld4q_f64(ip.add(base));
            let apr = vaddq_f64(r.0, r.1);
            let api = vaddq_f64(i.0, i.1);
            let bpr = vsubq_f64(r.0, r.1);
            let bpi = vsubq_f64(i.0, i.1);
            let cpr = vaddq_f64(r.2, r.3);
            let cpi = vaddq_f64(i.2, i.3);
            let dpr = vsubq_f64(r.2, r.3);
            let dpi = vsubq_f64(i.2, i.3);
            // f = (∓i)·d' = (isign·d'.im, −isign·d'.re)
            let fr = vmulq_f64(sign, dpi);
            let fi = vmulq_f64(nsign, dpr);
            let out_r = float64x2x4_t(
                vaddq_f64(apr, cpr),
                vaddq_f64(bpr, fr),
                vsubq_f64(apr, cpr),
                vsubq_f64(bpr, fr),
            );
            let out_i = float64x2x4_t(
                vaddq_f64(api, cpi),
                vaddq_f64(bpi, fi),
                vsubq_f64(api, cpi),
                vsubq_f64(bpi, fi),
            );
            vst4q_f64(rp.add(base), out_r);
            vst4q_f64(ip.add(base), out_i);
            base += 8;
        }
        while base < m {
            quad_scalar(re, im, base, 1, 1.0, 0.0, 1.0, 0.0, isign);
            base += 4;
        }
    }

    /// Fused radix-4 DIT butterfly (equivalent to two radix-2 stages). For each `j`:
    /// quad `(a,b,c,d) = arr[base+{j, j+h, j+2h, j+3h}]`, inner twiddle `wa = ω_2h^j`, outer
    /// `w0 = ω_4h^j`, and `wB1 = -i·w0` (forward) via the `isign` sign on the imaginary cross-term:
    /// ```text
    /// a'=a+wa·b  b'=a−wa·b   c'=c+wa·d  d'=c−wa·d
    /// e=w0·c'    f=(∓i)·(w0·d')
    /// out = [a'+e, b'+f, a'−e, b'−f]   at  j, j+h, j+2h, j+3h
    /// ```
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn butterfly4(
        re: &mut [f64],
        im: &mut [f64],
        wa_re: &[f64],
        wa_im: &[f64],
        w0_re: &[f64],
        w0_im: &[f64],
        h: usize,
        isign: f64,
    ) {
        #[cfg(target_arch = "aarch64")]
        {
            if h >= 2 {
                unsafe { neon4(re, im, wa_re, wa_im, w0_re, w0_im, h, isign) };
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if h >= 4
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
            {
                unsafe { avx4(re, im, wa_re, wa_im, w0_re, w0_im, h, isign) };
                return;
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            if h >= 2 {
                unsafe { wasm4(re, im, wa_re, wa_im, w0_re, w0_im, h, isign) };
                return;
            }
        }
        scalar4(re, im, wa_re, wa_im, w0_re, w0_im, h, isign);
    }

    /// simd128 fused radix-4 butterfly (two `j` lanes per iteration) for the scored wasm
    /// build — the same shape as the NEON kernel with mul+add in place of fused FMA.
    #[cfg(target_arch = "wasm32")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn wasm4(
        re: &mut [f64],
        im: &mut [f64],
        wa_re: &[f64],
        wa_im: &[f64],
        w0_re: &[f64],
        w0_im: &[f64],
        h: usize,
        isign: f64,
    ) {
        use core::arch::wasm32::*;
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let sign = f64x2_splat(isign);
        let nsign = f64x2_splat(-isign);
        let chunks = h / 2;
        for c in 0..chunks {
            let o = c * 2;
            let (o0, o1, o2, o3) = (o, o + h, o + 2 * h, o + 3 * h);
            let war = v128_load(wa_re.as_ptr().add(o) as *const v128);
            let wai = v128_load(wa_im.as_ptr().add(o) as *const v128);
            let w0r = v128_load(w0_re.as_ptr().add(o) as *const v128);
            let w0i = v128_load(w0_im.as_ptr().add(o) as *const v128);
            let ar = v128_load(rp.add(o0) as *const v128);
            let ai = v128_load(ip.add(o0) as *const v128);
            let br = v128_load(rp.add(o1) as *const v128);
            let bi = v128_load(ip.add(o1) as *const v128);
            let cr = v128_load(rp.add(o2) as *const v128);
            let ci = v128_load(ip.add(o2) as *const v128);
            let dr = v128_load(rp.add(o3) as *const v128);
            let di = v128_load(ip.add(o3) as *const v128);
            // wa·b, wa·d
            let wbr = f64x2_sub(f64x2_mul(br, war), f64x2_mul(bi, wai));
            let wbi = f64x2_add(f64x2_mul(br, wai), f64x2_mul(bi, war));
            let wdr = f64x2_sub(f64x2_mul(dr, war), f64x2_mul(di, wai));
            let wdi = f64x2_add(f64x2_mul(dr, wai), f64x2_mul(di, war));
            let apr = f64x2_add(ar, wbr);
            let api = f64x2_add(ai, wbi);
            let bpr = f64x2_sub(ar, wbr);
            let bpi = f64x2_sub(ai, wbi);
            let cpr = f64x2_add(cr, wdr);
            let cpi = f64x2_add(ci, wdi);
            let dpr = f64x2_sub(cr, wdr);
            let dpi = f64x2_sub(ci, wdi);
            // e = w0·c'
            let er = f64x2_sub(f64x2_mul(cpr, w0r), f64x2_mul(cpi, w0i));
            let ei = f64x2_add(f64x2_mul(cpr, w0i), f64x2_mul(cpi, w0r));
            // g = w0·d' ; f = (isign·g.im, −isign·g.re)
            let gr = f64x2_sub(f64x2_mul(dpr, w0r), f64x2_mul(dpi, w0i));
            let gi = f64x2_add(f64x2_mul(dpr, w0i), f64x2_mul(dpi, w0r));
            let fr = f64x2_mul(sign, gi);
            let fi = f64x2_mul(nsign, gr);
            v128_store(rp.add(o0) as *mut v128, f64x2_add(apr, er));
            v128_store(ip.add(o0) as *mut v128, f64x2_add(api, ei));
            v128_store(rp.add(o2) as *mut v128, f64x2_sub(apr, er));
            v128_store(ip.add(o2) as *mut v128, f64x2_sub(api, ei));
            v128_store(rp.add(o1) as *mut v128, f64x2_add(bpr, fr));
            v128_store(ip.add(o1) as *mut v128, f64x2_add(bpi, fi));
            v128_store(rp.add(o3) as *mut v128, f64x2_sub(bpr, fr));
            v128_store(ip.add(o3) as *mut v128, f64x2_sub(bpi, fi));
        }
        for j in chunks * 2..h {
            quad_scalar(re, im, j, h, wa_re[j], wa_im[j], w0_re[j], w0_im[j], isign);
        }
    }

    /// The whole M=128 DIT stage pipeline in one NEON function: r4 h=1 (vld4 pairs),
    /// r4 h=4 (twiddles hoisted across the 8 blocks), r4 h=16, r2 h=64 — static trip
    /// counts, no per-stage dispatch, bit-identical arithmetic to the generic path.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn stages128_neon(
        re: &mut [f64],
        im: &mut [f64],
        isign: f64,
        wa4_re: &[f64],
        wa4_im: &[f64],
        w04_re: &[f64],
        w04_im: &[f64],
        wa16_re: &[f64],
        wa16_im: &[f64],
        w016_re: &[f64],
        w016_im: &[f64],
        t_wr: &[f64],
        t_wi: &[f64],
    ) {
        use std::arch::aarch64::*;
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let sign = vdupq_n_f64(isign);
        let nsign = vdupq_n_f64(-isign);
        // ---- stage h=1 (radix-4, twiddle-free): 16 vld4 pair passes ----
        neon4_h1(re, im, 128, isign);
        // ---- radix-4 butterfly body on two j-lanes at (o0..o3) ----
        macro_rules! bf4 {
            ($o0:expr, $o1:expr, $o2:expr, $o3:expr, $war:expr, $wai:expr, $w0r:expr, $w0i:expr) => {{
                let ar = vld1q_f64(rp.add($o0));
                let ai = vld1q_f64(ip.add($o0));
                let br = vld1q_f64(rp.add($o1));
                let bi = vld1q_f64(ip.add($o1));
                let cr = vld1q_f64(rp.add($o2));
                let ci = vld1q_f64(ip.add($o2));
                let dr = vld1q_f64(rp.add($o3));
                let di = vld1q_f64(ip.add($o3));
                let wbr = vfmsq_f64(vmulq_f64(br, $war), bi, $wai);
                let wbi = vfmaq_f64(vmulq_f64(br, $wai), bi, $war);
                let wdr = vfmsq_f64(vmulq_f64(dr, $war), di, $wai);
                let wdi = vfmaq_f64(vmulq_f64(dr, $wai), di, $war);
                let apr = vaddq_f64(ar, wbr);
                let api = vaddq_f64(ai, wbi);
                let bpr = vsubq_f64(ar, wbr);
                let bpi = vsubq_f64(ai, wbi);
                let cpr = vaddq_f64(cr, wdr);
                let cpi = vaddq_f64(ci, wdi);
                let dpr = vsubq_f64(cr, wdr);
                let dpi = vsubq_f64(ci, wdi);
                let er = vfmsq_f64(vmulq_f64(cpr, $w0r), cpi, $w0i);
                let ei = vfmaq_f64(vmulq_f64(cpr, $w0i), cpi, $w0r);
                let gr = vfmsq_f64(vmulq_f64(dpr, $w0r), dpi, $w0i);
                let gi = vfmaq_f64(vmulq_f64(dpr, $w0i), dpi, $w0r);
                let fr = vmulq_f64(sign, gi);
                let fi = vmulq_f64(nsign, gr);
                vst1q_f64(rp.add($o0), vaddq_f64(apr, er));
                vst1q_f64(ip.add($o0), vaddq_f64(api, ei));
                vst1q_f64(rp.add($o2), vsubq_f64(apr, er));
                vst1q_f64(ip.add($o2), vsubq_f64(api, ei));
                vst1q_f64(rp.add($o1), vaddq_f64(bpr, fr));
                vst1q_f64(ip.add($o1), vaddq_f64(bpi, fi));
                vst1q_f64(rp.add($o3), vsubq_f64(bpr, fr));
                vst1q_f64(ip.add($o3), vsubq_f64(bpi, fi));
            }};
        }
        // ---- stage h=4: 2 j-chunks × 8 blocks, twiddles hoisted across blocks ----
        {
            let war0 = vld1q_f64(wa4_re.as_ptr());
            let wai0 = vld1q_f64(wa4_im.as_ptr());
            let w0r0 = vld1q_f64(w04_re.as_ptr());
            let w0i0 = vld1q_f64(w04_im.as_ptr());
            let war1 = vld1q_f64(wa4_re.as_ptr().add(2));
            let wai1 = vld1q_f64(wa4_im.as_ptr().add(2));
            let w0r1 = vld1q_f64(w04_re.as_ptr().add(2));
            let w0i1 = vld1q_f64(w04_im.as_ptr().add(2));
            let mut base = 0usize;
            while base < 128 {
                bf4!(base, base + 4, base + 8, base + 12, war0, wai0, w0r0, w0i0);
                bf4!(base + 2, base + 6, base + 10, base + 14, war1, wai1, w0r1, w0i1);
                base += 16;
            }
        }
        // ---- stage h=16: 8 j-chunks × 2 blocks ----
        {
            let mut o = 0usize;
            while o < 16 {
                let war = vld1q_f64(wa16_re.as_ptr().add(o));
                let wai = vld1q_f64(wa16_im.as_ptr().add(o));
                let w0r = vld1q_f64(w016_re.as_ptr().add(o));
                let w0i = vld1q_f64(w016_im.as_ptr().add(o));
                bf4!(o, o + 16, o + 32, o + 48, war, wai, w0r, w0i);
                bf4!(64 + o, 64 + o + 16, 64 + o + 32, 64 + o + 48, war, wai, w0r, w0i);
                o += 2;
            }
        }
        // ---- trailing r2 stage h=64 ----
        {
            let mut o = 0usize;
            while o < 64 {
                let wr = vld1q_f64(t_wr.as_ptr().add(o));
                let wi = vld1q_f64(t_wi.as_ptr().add(o));
                let ar = vld1q_f64(rp.add(o));
                let ai = vld1q_f64(ip.add(o));
                let br = vld1q_f64(rp.add(o + 64));
                let bi = vld1q_f64(ip.add(o + 64));
                // NB: mul+add (NOT fused) — matches the scalar r2 path the generic
                // pipeline uses on aarch64, so results stay bit-identical.
                let tr = vsubq_f64(vmulq_f64(br, wr), vmulq_f64(bi, wi));
                let ti = vaddq_f64(vmulq_f64(br, wi), vmulq_f64(bi, wr));
                vst1q_f64(rp.add(o), vaddq_f64(ar, tr));
                vst1q_f64(ip.add(o), vaddq_f64(ai, ti));
                vst1q_f64(rp.add(o + 64), vsubq_f64(ar, tr));
                vst1q_f64(ip.add(o + 64), vsubq_f64(ai, ti));
                o += 2;
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn scalar4(
        re: &mut [f64],
        im: &mut [f64],
        wa_re: &[f64],
        wa_im: &[f64],
        w0_re: &[f64],
        w0_im: &[f64],
        h: usize,
        isign: f64,
    ) {
        for j in 0..h {
            quad_scalar(re, im, j, h, wa_re[j], wa_im[j], w0_re[j], w0_im[j], isign);
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn quad_scalar(
        re: &mut [f64],
        im: &mut [f64],
        j: usize,
        h: usize,
        war: f64,
        wai: f64,
        w0r: f64,
        w0i: f64,
        isign: f64,
    ) {
        let (i0, i1, i2, i3) = (j, j + h, j + 2 * h, j + 3 * h);
        let (ar, ai) = (re[i0], im[i0]);
        let (br, bi) = (re[i1], im[i1]);
        let (cr, ci) = (re[i2], im[i2]);
        let (dr, di) = (re[i3], im[i3]);
        // a' = a + wa·b ; b' = a − wa·b
        let wbr = br * war - bi * wai;
        let wbi = br * wai + bi * war;
        let (apr, api) = (ar + wbr, ai + wbi);
        let (bpr, bpi) = (ar - wbr, ai - wbi);
        // c' = c + wa·d ; d' = c − wa·d
        let wdr = dr * war - di * wai;
        let wdi = dr * wai + di * war;
        let (cpr, cpi) = (cr + wdr, ci + wdi);
        let (dpr, dpi) = (cr - wdr, ci - wdi);
        // e = w0·c'
        let er = cpr * w0r - cpi * w0i;
        let ei = cpr * w0i + cpi * w0r;
        // g = w0·d' ; f = (∓i)·g  →  f = (isign·g.im, −isign·g.re)
        let gr = dpr * w0r - dpi * w0i;
        let gi = dpr * w0i + dpi * w0r;
        let fr = isign * gi;
        let fi = -isign * gr;
        re[i0] = apr + er;
        im[i0] = api + ei;
        re[i2] = apr - er;
        im[i2] = api - ei;
        re[i1] = bpr + fr;
        im[i1] = bpi + fi;
        re[i3] = bpr - fr;
        im[i3] = bpi - fi;
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn neon4(
        re: &mut [f64],
        im: &mut [f64],
        wa_re: &[f64],
        wa_im: &[f64],
        w0_re: &[f64],
        w0_im: &[f64],
        h: usize,
        isign: f64,
    ) {
        use std::arch::aarch64::*;
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let sign = vdupq_n_f64(isign);
        let nsign = vdupq_n_f64(-isign);
        let chunks = h / 2;
        for c in 0..chunks {
            let o = c * 2;
            let (o0, o1, o2, o3) = (o, o + h, o + 2 * h, o + 3 * h);
            let war = vld1q_f64(wa_re.as_ptr().add(o));
            let wai = vld1q_f64(wa_im.as_ptr().add(o));
            let w0r = vld1q_f64(w0_re.as_ptr().add(o));
            let w0i = vld1q_f64(w0_im.as_ptr().add(o));
            let ar = vld1q_f64(rp.add(o0));
            let ai = vld1q_f64(ip.add(o0));
            let br = vld1q_f64(rp.add(o1));
            let bi = vld1q_f64(ip.add(o1));
            let cr = vld1q_f64(rp.add(o2));
            let ci = vld1q_f64(ip.add(o2));
            let dr = vld1q_f64(rp.add(o3));
            let di = vld1q_f64(ip.add(o3));
            // wa·b, wa·d
            let wbr = vfmsq_f64(vmulq_f64(br, war), bi, wai);
            let wbi = vfmaq_f64(vmulq_f64(br, wai), bi, war);
            let wdr = vfmsq_f64(vmulq_f64(dr, war), di, wai);
            let wdi = vfmaq_f64(vmulq_f64(dr, wai), di, war);
            let apr = vaddq_f64(ar, wbr);
            let api = vaddq_f64(ai, wbi);
            let bpr = vsubq_f64(ar, wbr);
            let bpi = vsubq_f64(ai, wbi);
            let cpr = vaddq_f64(cr, wdr);
            let cpi = vaddq_f64(ci, wdi);
            let dpr = vsubq_f64(cr, wdr);
            let dpi = vsubq_f64(ci, wdi);
            // e = w0·c'
            let er = vfmsq_f64(vmulq_f64(cpr, w0r), cpi, w0i);
            let ei = vfmaq_f64(vmulq_f64(cpr, w0i), cpi, w0r);
            // g = w0·d' ; f = (isign·g.im, −isign·g.re)
            let gr = vfmsq_f64(vmulq_f64(dpr, w0r), dpi, w0i);
            let gi = vfmaq_f64(vmulq_f64(dpr, w0i), dpi, w0r);
            let fr = vmulq_f64(sign, gi);
            let fi = vmulq_f64(nsign, gr);
            vst1q_f64(rp.add(o0), vaddq_f64(apr, er));
            vst1q_f64(ip.add(o0), vaddq_f64(api, ei));
            vst1q_f64(rp.add(o2), vsubq_f64(apr, er));
            vst1q_f64(ip.add(o2), vsubq_f64(api, ei));
            vst1q_f64(rp.add(o1), vaddq_f64(bpr, fr));
            vst1q_f64(ip.add(o1), vaddq_f64(bpi, fi));
            vst1q_f64(rp.add(o3), vsubq_f64(bpr, fr));
            vst1q_f64(ip.add(o3), vsubq_f64(bpi, fi));
        }
        for j in chunks * 2..h {
            quad_scalar(re, im, j, h, wa_re[j], wa_im[j], w0_re[j], w0_im[j], isign);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn avx4(
        re: &mut [f64],
        im: &mut [f64],
        wa_re: &[f64],
        wa_im: &[f64],
        w0_re: &[f64],
        w0_im: &[f64],
        h: usize,
        isign: f64,
    ) {
        use std::arch::x86_64::*;
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let sign = _mm256_set1_pd(isign);
        let nsign = _mm256_set1_pd(-isign);
        let chunks = h / 4;
        for c in 0..chunks {
            let o = c * 4;
            let (o0, o1, o2, o3) = (o, o + h, o + 2 * h, o + 3 * h);
            let war = _mm256_loadu_pd(wa_re.as_ptr().add(o));
            let wai = _mm256_loadu_pd(wa_im.as_ptr().add(o));
            let w0r = _mm256_loadu_pd(w0_re.as_ptr().add(o));
            let w0i = _mm256_loadu_pd(w0_im.as_ptr().add(o));
            let ar = _mm256_loadu_pd(rp.add(o0));
            let ai = _mm256_loadu_pd(ip.add(o0));
            let br = _mm256_loadu_pd(rp.add(o1));
            let bi = _mm256_loadu_pd(ip.add(o1));
            let cr = _mm256_loadu_pd(rp.add(o2));
            let ci = _mm256_loadu_pd(ip.add(o2));
            let dr = _mm256_loadu_pd(rp.add(o3));
            let di = _mm256_loadu_pd(ip.add(o3));
            let wbr = _mm256_fmsub_pd(br, war, _mm256_mul_pd(bi, wai));
            let wbi = _mm256_fmadd_pd(br, wai, _mm256_mul_pd(bi, war));
            let wdr = _mm256_fmsub_pd(dr, war, _mm256_mul_pd(di, wai));
            let wdi = _mm256_fmadd_pd(dr, wai, _mm256_mul_pd(di, war));
            let apr = _mm256_add_pd(ar, wbr);
            let api = _mm256_add_pd(ai, wbi);
            let bpr = _mm256_sub_pd(ar, wbr);
            let bpi = _mm256_sub_pd(ai, wbi);
            let cpr = _mm256_add_pd(cr, wdr);
            let cpi = _mm256_add_pd(ci, wdi);
            let dpr = _mm256_sub_pd(cr, wdr);
            let dpi = _mm256_sub_pd(ci, wdi);
            let er = _mm256_fmsub_pd(cpr, w0r, _mm256_mul_pd(cpi, w0i));
            let ei = _mm256_fmadd_pd(cpr, w0i, _mm256_mul_pd(cpi, w0r));
            let gr = _mm256_fmsub_pd(dpr, w0r, _mm256_mul_pd(dpi, w0i));
            let gi = _mm256_fmadd_pd(dpr, w0i, _mm256_mul_pd(dpi, w0r));
            let fr = _mm256_mul_pd(sign, gi);
            let fi = _mm256_mul_pd(nsign, gr);
            _mm256_storeu_pd(rp.add(o0), _mm256_add_pd(apr, er));
            _mm256_storeu_pd(ip.add(o0), _mm256_add_pd(api, ei));
            _mm256_storeu_pd(rp.add(o2), _mm256_sub_pd(apr, er));
            _mm256_storeu_pd(ip.add(o2), _mm256_sub_pd(api, ei));
            _mm256_storeu_pd(rp.add(o1), _mm256_add_pd(bpr, fr));
            _mm256_storeu_pd(ip.add(o1), _mm256_add_pd(bpi, fi));
            _mm256_storeu_pd(rp.add(o3), _mm256_sub_pd(bpr, fr));
            _mm256_storeu_pd(ip.add(o3), _mm256_sub_pd(bpi, fi));
        }
        for j in chunks * 4..h {
            quad_scalar(re, im, j, h, wa_re[j], wa_im[j], w0_re[j], w0_im[j], isign);
        }
    }

    // ----- radix-2 (trailing stage) -----

    #[inline]
    pub fn butterfly2(re: &mut [f64], im: &mut [f64], wr: &[f64], wi: &[f64], half: usize) {
        let (lo_re, hi_re) = re.split_at_mut(half);
        let (lo_im, hi_im) = im.split_at_mut(half);
        #[cfg(target_arch = "wasm32")]
        {
            if half >= 2 {
                unsafe { wasm2(lo_re, hi_re, lo_im, hi_im, wr, wi, half) };
                return;
            }
        }
        #[allow(unreachable_code)]
        for j in 0..half {
            let (wrj, wij) = (wr[j], wi[j]);
            let (xr, xi) = (hi_re[j], hi_im[j]);
            let br = xr * wrj - xi * wij;
            let bi = xr * wij + xi * wrj;
            let (ar, ai) = (lo_re[j], lo_im[j]);
            lo_re[j] = ar + br;
            lo_im[j] = ai + bi;
            hi_re[j] = ar - br;
            hi_im[j] = ai - bi;
        }
    }

    /// simd128 radix-2 stage, two `j` lanes per iteration.
    #[cfg(target_arch = "wasm32")]
    unsafe fn wasm2(lo_re: &mut [f64], hi_re: &mut [f64], lo_im: &mut [f64], hi_im: &mut [f64], wr: &[f64], wi: &[f64], half: usize) {
        use core::arch::wasm32::*;
        let chunks = half / 2;
        for c in 0..chunks {
            let o = c * 2;
            let wrv = v128_load(wr.as_ptr().add(o) as *const v128);
            let wiv = v128_load(wi.as_ptr().add(o) as *const v128);
            let xr = v128_load(hi_re.as_ptr().add(o) as *const v128);
            let xi = v128_load(hi_im.as_ptr().add(o) as *const v128);
            let br = f64x2_sub(f64x2_mul(xr, wrv), f64x2_mul(xi, wiv));
            let bi = f64x2_add(f64x2_mul(xr, wiv), f64x2_mul(xi, wrv));
            let ar = v128_load(lo_re.as_ptr().add(o) as *const v128);
            let ai = v128_load(lo_im.as_ptr().add(o) as *const v128);
            v128_store(lo_re.as_mut_ptr().add(o) as *mut v128, f64x2_add(ar, br));
            v128_store(lo_im.as_mut_ptr().add(o) as *mut v128, f64x2_add(ai, bi));
            v128_store(hi_re.as_mut_ptr().add(o) as *mut v128, f64x2_sub(ar, br));
            v128_store(hi_im.as_mut_ptr().add(o) as *mut v128, f64x2_sub(ai, bi));
        }
        for j in chunks * 2..half {
            let (wrj, wij) = (wr[j], wi[j]);
            let (xr, xi) = (hi_re[j], hi_im[j]);
            let br = xr * wrj - xi * wij;
            let bi = xr * wij + xi * wrj;
            let (ar, ai) = (lo_re[j], lo_im[j]);
            lo_re[j] = ar + br;
            lo_im[j] = ai + bi;
            hi_re[j] = ar - br;
            hi_im[j] = ai - bi;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Naive O(M²) DFT reference for the internal cyclic transform.
    fn naive(re: &[f64], im: &[f64], forward: bool) -> (Vec<f64>, Vec<f64>) {
        let m = re.len();
        let sign = if forward { -1.0 } else { 1.0 };
        let (mut or, mut oi) = (vec![0.0; m], vec![0.0; m]);
        for k in 0..m {
            for j in 0..m {
                let ang = sign * 2.0 * std::f64::consts::PI * (j * k) as f64 / m as f64;
                let (c, s) = (ang.cos(), ang.sin());
                or[k] += re[j] * c - im[j] * s;
                oi[k] += re[j] * s + im[j] * c;
            }
        }
        (or, oi)
    }

    fn check(n: usize) {
        let f = NegacyclicFft::new(n);
        let m = f.m;
        for &fwd in &[true, false] {
            let re0: Vec<f64> = (0..m).map(|j| (j as f64 * 1.3 + 0.2).sin() * 7.0).collect();
            let im0: Vec<f64> = (0..m).map(|j| (j as f64 * 0.7 - 0.1).cos() * 3.0).collect();
            let (mut re, mut im) = (re0.clone(), im0.clone());
            f.transform(&mut re, &mut im, fwd);
            let (er, ei) = naive(&re0, &im0, fwd);
            for k in 0..m {
                assert!((re[k] - er[k]).abs() < 1e-7, "n={n} re[{k}] fwd={fwd}: {} vs {}", re[k], er[k]);
                assert!((im[k] - ei[k]).abs() < 1e-7, "n={n} im[{k}] fwd={fwd}");
            }
        }
    }

    #[test]
    fn transform_matches_naive_dft() {
        // Even log2(M): M=16,64 (pure radix-4); odd: M=8,32,512 (radix-4 + trailing radix-2).
        for &n in &[16usize, 32, 64, 128, 1024] {
            check(n);
        }
    }

    #[test]
    #[ignore] // timing probe: cargo test --release fft::tests::timing -- --ignored --nocapture
    fn timing() {
        use std::time::Instant;
        let f = NegacyclicFft::new(1024); // N=1024, M=512 (our bootstrap size)
        let coeffs: Vec<f64> = (0..1024i64).map(|j| ((j.wrapping_mul(2654435761) >> 20) & 0xffff) as f64).collect();
        let mut spec = vec![0.0f64; 1024];
        let mut out = vec![0u64; 1024];
        let iters = 200_000;
        let t0 = Instant::now();
        for _ in 0..iters {
            f.forward_digits_into(std::hint::black_box(&coeffs), &mut spec);
            std::hint::black_box(&spec);
        }
        let fwd = t0.elapsed().as_nanos() as f64 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters {
            f.inverse_into(std::hint::black_box(&spec), &mut out);
            std::hint::black_box(&out);
        }
        let inv = t1.elapsed().as_nanos() as f64 / iters as f64;
        eprintln!("forward {fwd:.0} ns/op   inverse {inv:.0} ns/op");
    }
}
