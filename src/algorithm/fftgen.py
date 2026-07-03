#!/usr/bin/env python3
"""Generator for fft_gen.rs — fully-unrolled M=128 negacyclic FFT kernels (wasm simd128).

Under the gas metric (wasmtime fuel ≈ one unit per executed instruction), loop
bookkeeping, index arithmetic and twiddle loads cost as much as the FLOPs they
orchestrate. This script unrolls the whole forward/inverse pipeline for the fixed
transform size M = N/2 = 128 into straight-line code: every address is a literal
folded into the load/store offset, every twiddle a `v128` constant, the bit-reversal
permutation wired directly into the emitted indices.

Emitted functions (see fft_gen.rs):
  fwd128(coeffs, re, im, spec)   = twist-pack → DIT stages (R4 h=1,4,16; R2 tail) → untangle
  inv_add128(spec, re, im, out)  = omega-manip → inverse stages → untwist+reduce, out[j] += …

Regenerate with:  python3 src/algorithm/fftgen.py > src/algorithm/fft_gen.rs
The output is committed; this generator is the source of truth for its structure.
"""
import math

M = 128
N = 2 * M
LOG2M = 7

def rev(j, bits=LOG2M):
    out = 0
    for _ in range(bits):
        out = (out << 1) | (j & 1)
        j >>= 1
    return out

def fl(x):
    """Exact round-trip f64 literal."""
    return repr(float(x)) + "f64"

lines = []
emit = lines.append
_ctr = [0]
def v():
    _ctr[0] += 1
    return f"v{_ctr[0]}"

def vconst(a, b):
    return f"core::mem::transmute::<[f64; 2], v128>([{fl(a)}, {fl(b)}])"

# ---- complex helpers on (re, im) v128 pairs: returns (re_expr_var, im_expr_var) ----
def cmul_const(xr, xi, wr0, wi0, wr1, wi1):
    """(xr,xi) · const w, pairwise lanes."""
    wr, wi = v(), v()
    emit(f"    let {wr} = {vconst(wr0, wr1)};")
    emit(f"    let {wi} = {vconst(wi0, wi1)};")
    pr, pi = v(), v()
    emit(f"    let {pr} = f64x2_sub(f64x2_mul({xr}, {wr}), f64x2_mul({xi}, {wi}));")
    emit(f"    let {pi} = f64x2_add(f64x2_mul({xr}, {wi}), f64x2_mul({xi}, {wr}));")
    return pr, pi

def load(ptr, idx):
    x = v()
    emit(f"    let {x} = v128_load({ptr}.add({idx}) as *const v128);")
    return x

def store(ptr, idx, val):
    emit(f"    v128_store({ptr}.add({idx}) as *mut v128, {val});")

def add(a, b):
    x = v(); emit(f"    let {x} = f64x2_add({a}, {b});"); return x
def sub(a, b):
    x = v(); emit(f"    let {x} = f64x2_sub({a}, {b});"); return x
def neg(a):
    x = v(); emit(f"    let {x} = f64x2_neg({a});"); return x
def revlanes(a):
    x = v(); emit(f"    let {x} = i64x2_shuffle::<1, 0>({a}, {a});"); return x

# ---------------------------------------------------------------------------
# DIT stages for M=128: R4 h=1, h=4, h=16, then R2 tail half=64.
# ---------------------------------------------------------------------------
def emit_stages(forward):
    sgn = 1.0 if forward else -1.0
    # ---- h=1 stage: quads at consecutive indices, unit twiddles; two blocks per iter ----
    for base in range(0, M, 8):
        for arr in ("re", "im"):
            for off, name in ((0, "v0"), (2, "v1"), (4, "v2"), (6, "v3")):
                emit(f"    let {name}_{arr}_{base} = v128_load({arr}.add({base + off}) as *const v128);")
        # deinterleave: a={x0,x4} b={x1,x5} c={x2,x6} d={x3,x7}
        names = {}
        for arr in ("re", "im"):
            a = v(); emit(f"    let {a} = i64x2_shuffle::<0, 2>(v0_{arr}_{base}, v2_{arr}_{base});")
            b = v(); emit(f"    let {b} = i64x2_shuffle::<1, 3>(v0_{arr}_{base}, v2_{arr}_{base});")
            c = v(); emit(f"    let {c} = i64x2_shuffle::<0, 2>(v1_{arr}_{base}, v3_{arr}_{base});")
            d = v(); emit(f"    let {d} = i64x2_shuffle::<1, 3>(v1_{arr}_{base}, v3_{arr}_{base});")
            names[arr] = (a, b, c, d)
        (ar, br, cr, dr) = names["re"]
        (ai, bi, ci, di) = names["im"]
        apr, api = add(ar, br), add(ai, bi)
        bpr, bpi = sub(ar, br), sub(ai, bi)
        cpr, cpi = add(cr, dr), add(ci, di)
        dpr, dpi = sub(cr, dr), sub(ci, di)
        # f = (sgn·d'.im, −sgn·d'.re)
        if sgn > 0:
            fr, fi = dpi, neg(dpr)
        else:
            fr, fi = neg(dpi), dpr
        o0r, o1r, o2r, o3r = add(apr, cpr), add(bpr, fr), sub(apr, cpr), sub(bpr, fr)
        o0i, o1i, o2i, o3i = add(api, cpi), add(bpi, fi), sub(api, cpi), sub(bpi, fi)
        for arr, (o0, o1, o2, o3) in (("re", (o0r, o1r, o2r, o3r)), ("im", (o0i, o1i, o2i, o3i))):
            s0 = v(); emit(f"    let {s0} = i64x2_shuffle::<0, 2>({o0}, {o1});")
            s1 = v(); emit(f"    let {s1} = i64x2_shuffle::<0, 2>({o2}, {o3});")
            s2 = v(); emit(f"    let {s2} = i64x2_shuffle::<1, 3>({o0}, {o1});")
            s3 = v(); emit(f"    let {s3} = i64x2_shuffle::<1, 3>({o2}, {o3});")
            store(arr, base, s0); store(arr, base + 2, s1)
            store(arr, base + 4, s2); store(arr, base + 6, s3)
    # ---- R4 stages h=4 and h=16 ----
    for h in (4, 16):
        block = 4 * h
        for base in range(0, M, block):
            for j in range(0, h, 2):
                wa = [complex(math.cos(-2 * math.pi * (j + t) / (2 * h)), sgn * math.sin(-2 * math.pi * (j + t) / (2 * h))) for t in (0, 1)]
                w0 = [complex(math.cos(-2 * math.pi * (j + t) / (4 * h)), sgn * math.sin(-2 * math.pi * (j + t) / (4 * h))) for t in (0, 1)]
                i0, i1, i2, i3 = base + j, base + j + h, base + j + 2 * h, base + j + 3 * h
                ar, ai = load("re", i0), load("im", i0)
                br, bi = load("re", i1), load("im", i1)
                cr, ci = load("re", i2), load("im", i2)
                dr, di = load("re", i3), load("im", i3)
                wbr, wbi = cmul_const(br, bi, wa[0].real, wa[0].imag, wa[1].real, wa[1].imag)
                wdr, wdi = cmul_const(dr, di, wa[0].real, wa[0].imag, wa[1].real, wa[1].imag)
                apr, api = add(ar, wbr), add(ai, wbi)
                bpr, bpi = sub(ar, wbr), sub(ai, wbi)
                cpr, cpi = add(cr, wdr), add(ci, wdi)
                dpr, dpi = sub(cr, wdr), sub(ci, wdi)
                er, ei = cmul_const(cpr, cpi, w0[0].real, w0[0].imag, w0[1].real, w0[1].imag)
                gr, gi = cmul_const(dpr, dpi, w0[0].real, w0[0].imag, w0[1].real, w0[1].imag)
                if sgn > 0:
                    fr, fi = gi, neg(gr)
                else:
                    fr, fi = neg(gi), gr
                store("re", i0, add(apr, er)); store("im", i0, add(api, ei))
                store("re", i2, sub(apr, er)); store("im", i2, sub(api, ei))
                store("re", i1, add(bpr, fr)); store("im", i1, add(bpi, fi))
                store("re", i3, sub(bpr, fr)); store("im", i3, sub(bpi, fi))
    # ---- trailing R2, half = 64 ----
    half = 64
    for j in range(0, half, 2):
        w = [complex(math.cos(-2 * math.pi * (j + t) / (2 * half)), sgn * math.sin(-2 * math.pi * (j + t) / (2 * half))) for t in (0, 1)]
        xr, xi = load("re", j + half), load("im", j + half)
        br, bi = cmul_const(xr, xi, w[0].real, w[0].imag, w[1].real, w[1].imag)
        ar, ai = load("re", j), load("im", j)
        store("re", j, add(ar, br)); store("im", j, add(ai, bi))
        store("re", j + half, sub(ar, br)); store("im", j + half, sub(ai, bi))

# ---------------------------------------------------------------------------
# Emit file
# ---------------------------------------------------------------------------
print("//! GENERATED by fftgen.py — do not edit by hand; regenerate instead:")
print("//!   python3 src/algorithm/fftgen.py > src/algorithm/fft_gen.rs")
print("//!")
print("//! Fully-unrolled M=128 negacyclic-FFT kernels for the scored wasm build: every")
print("//! address is a literal, every twiddle a v128 constant, the bit-reversal wired")
print("//! into the emitted indices. See fftgen.py for the structure.")
print("#![allow(clippy::all)]")
print("#![cfg(target_arch = \"wasm32\")]")
print("use core::arch::wasm32::*;")
print()

# ---- fwd128: twist-pack + stages + untangle ----
_ctr[0] = 0
lines.clear()
emit("/// Forward transform of gadget digits: twist-pack (magic i64→f64, |x|<2^51),")
emit("/// DIT stages, negacyclic untangle into split-format `spec` (length 2M).")
emit("/// SAFETY: coeffs has 256 i64; re/im have 128 f64; spec has 256 f64; +simd128.")
emit("pub unsafe fn fwd128(coeffs: &[i64; 256], spec: &mut [f64; 256]) {")
emit("    let mut re_buf = [0.0f64; 128];")
emit("    let mut im_buf = [0.0f64; 128];")
emit("    let re = re_buf.as_mut_ptr();")
emit("    let im = im_buf.as_mut_ptr();")
emit("    let coeffs = coeffs.as_ptr();")
emit("    let spec = spec.as_mut_ptr();")
emit(f"    let magic_i = i64x2_splat(0x4338_0000_0000_0000);")
emit(f"    let magic_f = f64x2_splat({fl(6755399441055744.0)});")
for j in range(0, M, 2):
    tw = [complex(math.cos(-math.pi * (j + t) / M), math.sin(-math.pi * (j + t) / M)) for t in (0, 1)]
    v0 = load("coeffs", 2 * j)
    v1 = load("coeffs", 2 * j + 2)
    ev = v(); emit(f"    let {ev} = i64x2_shuffle::<0, 2>({v0}, {v1});")
    od = v(); emit(f"    let {od} = i64x2_shuffle::<1, 3>({v0}, {v1});")
    cr = v(); emit(f"    let {cr} = f64x2_sub(i64x2_add({ev}, magic_i), magic_f);")
    ci = v(); emit(f"    let {ci} = f64x2_sub(i64x2_add({od}, magic_i), magic_f);")
    pr, pi = cmul_const(cr, ci, tw[0].real, tw[0].imag, tw[1].real, tw[1].imag)
    r0, r1 = rev(j), rev(j + 1)
    emit(f"    *re.add({r0}) = f64x2_extract_lane::<0>({pr});")
    emit(f"    *re.add({r1}) = f64x2_extract_lane::<1>({pr});")
    emit(f"    *im.add({r0}) = f64x2_extract_lane::<0>({pi});")
    emit(f"    *im.add({r1}) = f64x2_extract_lane::<1>({pi});")
emit_stages(forward=True)
# untangle: spec[k] = e + w_k·t, pairs k and mirror m−1−k
for k in range(0, M, 2):
    om = [complex(math.cos(-math.pi * (2 * (k + t) + 1) / N), math.sin(-math.pi * (2 * (k + t) + 1) / N)) for t in (0, 1)]
    ckr, cki = load("re", k), load("im", k)
    rr, ri = load("re", M - 2 - k), load("im", M - 2 - k)
    ccr = revlanes(rr)
    cci = neg(revlanes(ri))
    hr = v(); emit(f"    let {hr} = f64x2_splat(0.5f64);")
    er = v(); emit(f"    let {er} = f64x2_mul(f64x2_add({ckr}, {ccr}), {hr});")
    ei = v(); emit(f"    let {ei} = f64x2_mul(f64x2_add({cki}, {cci}), {hr});")
    dr, di = sub(ckr, ccr), sub(cki, cci)
    tr = v(); emit(f"    let {tr} = f64x2_mul({di}, {hr});")
    ti = v(); emit(f"    let {ti} = f64x2_mul({dr}, f64x2_splat(-0.5f64));")
    pr, pi = cmul_const(tr, ti, om[0].real, om[0].imag, om[1].real, om[1].imag)
    store("spec", k, add(er, pr))
    store("spec", M + k, add(ei, pi))
emit("}")
print("\n".join(lines))
print()

# ---- inv_add128: omega-manip + inverse stages + untwist/reduce accumulate ----
_ctr[0] = 0
lines.clear()
emit("/// Inverse of split-format `spec` accumulated into torus coefficients:")
emit("/// `out[j] += round(coeff_j)` (wrapping). omega-manip, inverse DIT stages,")
emit("/// untwist + mod-2^64 reduce (ties-even, matching f64x2_nearest).")
emit("/// SAFETY: spec has 256 f64; re/im have 128 f64; out has 256 u64; +simd128.")
emit("pub unsafe fn inv_add128(spec: &[f64; 256], out: &mut [u64; 256]) {")
emit("    let mut re_buf = [0.0f64; 128];")
emit("    let mut im_buf = [0.0f64; 128];")
emit("    let re = re_buf.as_mut_ptr();")
emit("    let im = im_buf.as_mut_ptr();")
emit("    let spec = spec.as_ptr();")
emit("    let out = out.as_mut_ptr();")
for k in range(0, M, 2):
    om = [complex(math.cos(-math.pi * (2 * (k + t) + 1) / N), math.sin(-math.pi * (2 * (k + t) + 1) / N)) for t in (0, 1)]
    oih = [0.5 / w for w in om]
    skr, ski = load("spec", k), load("spec", M + k)
    rr, ri = load("spec", M - 2 - k), load("spec", 2 * M - 2 - k)
    smr = revlanes(rr)
    smi = neg(revlanes(ri))
    hr = v(); emit(f"    let {hr} = f64x2_splat(0.5f64);")
    er = v(); emit(f"    let {er} = f64x2_mul(f64x2_add({skr}, {smr}), {hr});")
    ei = v(); emit(f"    let {ei} = f64x2_mul(f64x2_add({ski}, {smi}), {hr});")
    dr, di = sub(skr, smr), sub(ski, smi)
    orr, oii = cmul_const(dr, di, oih[0].real, oih[0].imag, oih[1].real, oih[1].imag)
    outr = sub(er, oii)
    outi = add(ei, orr)
    r0, r1 = rev(k), rev(k + 1)
    emit(f"    *re.add({r0}) = f64x2_extract_lane::<0>({outr});")
    emit(f"    *re.add({r1}) = f64x2_extract_lane::<1>({outr});")
    emit(f"    *im.add({r0}) = f64x2_extract_lane::<0>({outi});")
    emit(f"    *im.add({r1}) = f64x2_extract_lane::<1>({outi});")
emit_stages(forward=False)
emit(f"    let two64 = f64x2_splat({fl(2.0**64)});")
emit(f"    let inv64 = f64x2_splat({fl(2.0**-64)});")
for j in range(0, M, 2):
    tw = [complex(math.cos(-math.pi * (j + t) / M), math.sin(-math.pi * (j + t) / M)) for t in (0, 1)]
    un = [w.conjugate() / M for w in tw]
    rv, iv = load("re", j), load("im", j)
    cr, ci = cmul_const(rv, iv, un[0].real, un[0].imag, un[1].real, un[1].imag)
    for val, base_off in ((cr, 0), (ci, 1)):
        q = v(); emit(f"    let {q} = f64x2_nearest(f64x2_mul({val}, inv64));")
        r_ = v(); emit(f"    let {r_} = f64x2_nearest(f64x2_sub({val}, f64x2_mul({q}, two64)));")
        e0, e1 = v(), v()
        emit(f"    let {e0} = f64x2_extract_lane::<0>({r_}) as i64 as u64;")
        emit(f"    let {e1} = f64x2_extract_lane::<1>({r_}) as i64 as u64;")
        emit(f"    *out.add({2 * j + base_off}) = (*out.add({2 * j + base_off})).wrapping_add({e0});")
        emit(f"    *out.add({2 * j + 2 + base_off}) = (*out.add({2 * j + 2 + base_off})).wrapping_add({e1});")
emit("}")
print("\n".join(lines))

# ---- mac7: fused 7-row MAC over flattened GGSW row / accumulator buffers ----
# rows: 7 contiguous split-format spectra (7·2M f64); accs: 7·2M f64.
# FIRST=True overwrites (initializes) the accumulators, eliminating the zeroing pass.
def emit_mac7(first):
    name = "mac7_first128" if first else "mac7_add128"
    _ctr[0] = 0
    lines.clear()
    emit(f"/// Fused 7-row MAC (k+1=7, M=128), {'overwriting (first digit spectrum)' if first else 'accumulating'}:")
    emit(f"/// rows/accs are flattened 7×2M buffers, every offset a literal.")
    emit(f"/// SAFETY: spec has 2M f64; rows/accs have 7·2M f64; +simd128.")
    emit(f"pub unsafe fn {name}(spec: *const f64, rows: *const f64, accs: *mut f64) {{")
    for o in range(0, M, 2):
        xr = load("spec", o)
        xi = load("spec", M + o)
        for r in range(7):
            ro = r * 2 * M + o
            yr, yi = load("rows", ro), load("rows", M + ro)
            prr = v(); emit(f"    let {prr} = f64x2_sub(f64x2_mul({xr}, {yr}), f64x2_mul({xi}, {yi}));")
            pii = v(); emit(f"    let {pii} = f64x2_add(f64x2_mul({xr}, {yi}), f64x2_mul({xi}, {yr}));")
            if first:
                store("accs", ro, prr)
                store("accs", M + ro, pii)
            else:
                ar = load("accs", ro)
                ai = load("accs", M + ro)
                store("accs", ro, add(ar, prr))
                store("accs", M + ro, add(ai, pii))
    emit("}")
    print("\n".join(lines))
    print()

emit_mac7(first=True)
emit_mac7(first=False)

# ---- ks_mac600: straight-line key-switch row MAC for n=600 ----
# a[i] -= d·r[i] (wrapping, u64), 300 i64x2 pairs, literal offsets.
def emit_ksmac(n):
    _ctr[0] = 0
    lines.clear()
    emit(f"/// Straight-line key-switch row MAC for n={n}: `a[i] -= d·r[i]` (wrapping),")
    emit(f"/// two lanes per step, every offset literal.")
    emit(f"/// SAFETY: a and r have {n} u64; +simd128.")
    emit(f"pub unsafe fn ks_mac{n}(a: *mut u64, r: *const u64, d: u64) {{")
    emit(f"    let dv = i64x2_splat(d as i64);")
    for o in range(0, n, 2):
        rv = v(); emit(f"    let {rv} = v128_load(r.add({o}) as *const v128);")
        av = v(); emit(f"    let {av} = v128_load(a.add({o}) as *const v128);")
        emit(f"    v128_store(a.add({o}) as *mut v128, i64x2_sub({av}, i64x2_mul({rv}, dv)));")
    emit("}")
    print("\n".join(lines))
    print()

emit_ksmac(600)
