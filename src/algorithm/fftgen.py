#!/usr/bin/env python3
"""Generator for fft_gen.rs — fully-unrolled M=128 negacyclic FFT kernels (wasm simd128).

Under the gas metric (wasmtime fuel ≈ one unit per executed instruction), loop
bookkeeping, index arithmetic and twiddle loads cost as much as the FLOPs they
orchestrate. This script unrolls the whole forward/inverse pipeline for the fixed
transform size M = N/2 = 128 into straight-line code: every address is a literal
folded into the load/store offset, every twiddle a `v128` constant, the bit-reversal
permutation wired directly into the emitted indices. Scratch lives INSIDE the
kernels as non-escaping locals, so LLVM promotes the stage pipeline to SSA and the
intermediate stores/loads vanish from the wasm.

Emitted kernels:
  fwd128(coeffs, spec)                twist-pack → DIT stages → untangle (standalone)
  fwd_mac7_{first,add}128(coeffs, rows, accs)
                                      forward fused with the 7-row MAC: the spectrum
                                      never materializes; `first` overwrites accs
  inv_add128(spec, out)               omega-manip → inverse stages → untwist+reduce +=
  ks_mac600(a, r, d)                  key-switch row MAC, a[i] -= d·r[i]

Regenerate with:  python3 src/algorithm/fftgen.py > src/algorithm/fft_gen.rs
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
    return repr(float(x)) + "f64"

lines = []
emit = lines.append
_ctr = [0]
def v():
    _ctr[0] += 1
    return f"v{_ctr[0]}"

def vconst(a, b):
    return f"core::mem::transmute::<[f64; 2], v128>([{fl(a)}, {fl(b)}])"

def cmul_const(xr, xi, w0, w1):
    wr, wi = v(), v()
    emit(f"    let {wr} = {vconst(w0.real, w1.real)};")
    emit(f"    let {wi} = {vconst(w0.imag, w1.imag)};")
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

def wexp(num, den, sgn):
    """exp(-2πi·num/den), conjugated when sgn<0 (inverse transform)."""
    c = complex(math.cos(-2 * math.pi * num / den), math.sin(-2 * math.pi * num / den))
    return c if sgn > 0 else c.conjugate()

def emit_stages(forward):
    sgn = 1.0 if forward else -1.0
    # h=1: quads at consecutive indices, unit twiddles; two blocks per iteration.
    for base in range(0, M, 8):
        names = {}
        for arr in ("re", "im"):
            vs = [load(arr, base + off) for off in (0, 2, 4, 6)]
            a = v(); emit(f"    let {a} = i64x2_shuffle::<0, 2>({vs[0]}, {vs[2]});")
            b = v(); emit(f"    let {b} = i64x2_shuffle::<1, 3>({vs[0]}, {vs[2]});")
            c = v(); emit(f"    let {c} = i64x2_shuffle::<0, 2>({vs[1]}, {vs[3]});")
            d = v(); emit(f"    let {d} = i64x2_shuffle::<1, 3>({vs[1]}, {vs[3]});")
            names[arr] = (a, b, c, d)
        (ar, br, cr, dr) = names["re"]
        (ai, bi, ci, di) = names["im"]
        apr, api = add(ar, br), add(ai, bi)
        bpr, bpi = sub(ar, br), sub(ai, bi)
        cpr, cpi = add(cr, dr), add(ci, di)
        dpr, dpi = sub(cr, dr), sub(ci, di)
        if sgn > 0:
            fr, fi = dpi, neg(dpr)
        else:
            fr, fi = neg(dpi), dpr
        outs = {
            "re": (add(apr, cpr), add(bpr, fr), sub(apr, cpr), sub(bpr, fr)),
            "im": (add(api, cpi), add(bpi, fi), sub(api, cpi), sub(bpi, fi)),
        }
        for arr, (o0, o1, o2, o3) in outs.items():
            s0 = v(); emit(f"    let {s0} = i64x2_shuffle::<0, 2>({o0}, {o1});")
            s1 = v(); emit(f"    let {s1} = i64x2_shuffle::<0, 2>({o2}, {o3});")
            s2 = v(); emit(f"    let {s2} = i64x2_shuffle::<1, 3>({o0}, {o1});")
            s3 = v(); emit(f"    let {s3} = i64x2_shuffle::<1, 3>({o2}, {o3});")
            store(arr, base, s0); store(arr, base + 2, s1)
            store(arr, base + 4, s2); store(arr, base + 6, s3)
    # R4 stages h=4 and h=16.
    for h in (4, 16):
        for base in range(0, M, 4 * h):
            for j in range(0, h, 2):
                wa = [wexp(j + t, 2 * h, sgn) for t in (0, 1)]
                w0 = [wexp(j + t, 4 * h, sgn) for t in (0, 1)]
                i0, i1, i2, i3 = base + j, base + j + h, base + j + 2 * h, base + j + 3 * h
                ar, ai = load("re", i0), load("im", i0)
                br, bi = load("re", i1), load("im", i1)
                cr, ci = load("re", i2), load("im", i2)
                dr, di = load("re", i3), load("im", i3)
                wbr, wbi = cmul_const(br, bi, wa[0], wa[1])
                wdr, wdi = cmul_const(dr, di, wa[0], wa[1])
                apr, api = add(ar, wbr), add(ai, wbi)
                bpr, bpi = sub(ar, wbr), sub(ai, wbi)
                cpr, cpi = add(cr, wdr), add(ci, wdi)
                dpr, dpi = sub(cr, wdr), sub(ci, wdi)
                er, ei = cmul_const(cpr, cpi, w0[0], w0[1])
                gr, gi = cmul_const(dpr, dpi, w0[0], w0[1])
                if sgn > 0:
                    fr, fi = gi, neg(gr)
                else:
                    fr, fi = neg(gi), gr
                store("re", i0, add(apr, er)); store("im", i0, add(api, ei))
                store("re", i2, sub(apr, er)); store("im", i2, sub(api, ei))
                store("re", i1, add(bpr, fr)); store("im", i1, add(bpi, fi))
                store("re", i3, sub(bpr, fr)); store("im", i3, sub(bpi, fi))
    # trailing R2, half = 64.
    half = 64
    for j in range(0, half, 2):
        w = [wexp(j + t, 2 * half, sgn) for t in (0, 1)]
        xr, xi = load("re", j + half), load("im", j + half)
        br, bi = cmul_const(xr, xi, w[0], w[1])
        ar, ai = load("re", j), load("im", j)
        store("re", j, add(ar, br)); store("im", j, add(ai, bi))
        store("re", j + half, sub(ar, br)); store("im", j + half, sub(ai, bi))

BIASED_FWD_MAC = True

def emit_fwd(mac_rows=None, first=False):
    """Forward pipeline; mac_rows=None stores the spectrum, else fuses the row MAC."""
    _ctr[0] = 0
    lines.clear()
    if mac_rows is None:
        emit("/// Forward transform of gadget digits: twist-pack (magic i64→f64, |x|<2^51),")
        emit("/// DIT stages, negacyclic untangle into split-format `spec` (length 2M).")
        emit("pub unsafe fn fwd128(coeffs: &[i64; 256], spec: &mut [f64; 256]) {")
        emit("    let spec = spec.as_mut_ptr();")
    else:
        variant = "first" if first else "add"
        emit(f"/// Forward FFT fused with the {mac_rows}-row MAC: the untangled spectrum never")
        emit(f"/// materializes — each spectral pair feeds the row MACs in SSA.")
        emit(f"/// `{variant}` {'overwrites' if first else 'accumulates into'} the flattened accumulators.")
        emit(f"/// SAFETY: coeffs 256 i64; rows/accs flattened {mac_rows}×256 f64; +simd128.")
        emit(f"/// `coeffs` are magic-BIASED digits (digit + 1.5·2^52 as int bits, see decomp).")
        emit(f"pub unsafe fn fwd_mac{mac_rows}_{variant}128(coeffs: &[i64; 256], rows: *const f64, accs: *mut f64) {{")
    emit("    let mut re_buf = [0.0f64; 128];")
    emit("    let mut im_buf = [0.0f64; 128];")
    emit("    let re = re_buf.as_mut_ptr();")
    emit("    let im = im_buf.as_mut_ptr();")
    emit("    let coeffs = coeffs.as_ptr();")
    if mac_rows is None or not BIASED_FWD_MAC:
        emit("    let magic_i = i64x2_splat(0x4338_0000_0000_0000);")
    emit(f"    let magic_f = f64x2_splat({fl(6755399441055744.0)});")
    for j in range(0, M, 2):
        tw = [complex(math.cos(-math.pi * (j + t) / M), math.sin(-math.pi * (j + t) / M)) for t in (0, 1)]
        v0 = load("coeffs", 2 * j)
        v1 = load("coeffs", 2 * j + 2)
        ev = v(); emit(f"    let {ev} = i64x2_shuffle::<0, 2>({v0}, {v1});")
        od = v(); emit(f"    let {od} = i64x2_shuffle::<1, 3>({v0}, {v1});")
        if mac_rows is None or not BIASED_FWD_MAC:
            ev2, od2 = v(), v()
            emit(f"    let {ev2} = i64x2_add({ev}, magic_i);")
            emit(f"    let {od2} = i64x2_add({od}, magic_i);")
            ev, od = ev2, od2
        cr = v(); emit(f"    let {cr} = f64x2_sub({ev}, magic_f);")
        ci = v(); emit(f"    let {ci} = f64x2_sub({od}, magic_f);")
        pr, pi = cmul_const(cr, ci, tw[0], tw[1])
        r0, r1 = rev(j), rev(j + 1)
        emit(f"    *re.add({r0}) = f64x2_extract_lane::<0>({pr});")
        emit(f"    *re.add({r1}) = f64x2_extract_lane::<1>({pr});")
        emit(f"    *im.add({r0}) = f64x2_extract_lane::<0>({pi});")
        emit(f"    *im.add({r1}) = f64x2_extract_lane::<1>({pi});")
    emit_stages(forward=True)
    emit("    let half_c = f64x2_splat(0.5f64);")
    emit("    let nhalf_c = f64x2_splat(-0.5f64);")
    for k in range(0, M, 2):
        om = [complex(math.cos(-math.pi * (2 * (k + t) + 1) / N), math.sin(-math.pi * (2 * (k + t) + 1) / N)) for t in (0, 1)]
        ckr, cki = load("re", k), load("im", k)
        rr, ri = load("re", M - 2 - k), load("im", M - 2 - k)
        ccr = revlanes(rr)
        cci = neg(revlanes(ri))
        er = v(); emit(f"    let {er} = f64x2_mul(f64x2_add({ckr}, {ccr}), half_c);")
        ei = v(); emit(f"    let {ei} = f64x2_mul(f64x2_add({cki}, {cci}), half_c);")
        dr, di = sub(ckr, ccr), sub(cki, cci)
        tr = v(); emit(f"    let {tr} = f64x2_mul({di}, half_c);")
        ti = v(); emit(f"    let {ti} = f64x2_mul({dr}, nhalf_c);")
        pr, pi = cmul_const(tr, ti, om[0], om[1])
        xr, xi = add(er, pr), add(ei, pi)
        if mac_rows is None:
            store("spec", k, xr)
            store("spec", M + k, xi)
        else:
            for r_ in range(mac_rows):
                ro = r_ * 2 * M + k
                yr, yi = load("rows", ro), load("rows", M + ro)
                prr = v(); emit(f"    let {prr} = f64x2_sub(f64x2_mul({xr}, {yr}), f64x2_mul({xi}, {yi}));")
                pii = v(); emit(f"    let {pii} = f64x2_add(f64x2_mul({xr}, {yi}), f64x2_mul({xi}, {yr}));")
                if first:
                    store("accs", ro, prr)
                    store("accs", M + ro, pii)
                else:
                    ar_ = load("accs", ro)
                    ai_ = load("accs", M + ro)
                    store("accs", ro, add(ar_, prr))
                    store("accs", M + ro, add(ai_, pii))
    emit("}")
    print("\n".join(lines))
    print()

def emit_inv():
    _ctr[0] = 0
    lines.clear()
    emit("/// Inverse of split-format `spec` accumulated into torus coefficients:")
    emit("/// `out[j] += round(coeff_j)` (wrapping). omega-manip, inverse DIT stages,")
    emit("/// untwist + mod-2^64 reduce (ties-even, matching f64x2_nearest).")
    emit("pub unsafe fn inv_add128(spec: &[f64; 256], out: &mut [u64; 256]) {")
    emit("    let mut re_buf = [0.0f64; 128];")
    emit("    let mut im_buf = [0.0f64; 128];")
    emit("    let re = re_buf.as_mut_ptr();")
    emit("    let im = im_buf.as_mut_ptr();")
    emit("    let spec = spec.as_ptr();")
    emit("    let out = out.as_mut_ptr();")
    emit("    let half_c = f64x2_splat(0.5f64);")
    for k in range(0, M, 2):
        om = [complex(math.cos(-math.pi * (2 * (k + t) + 1) / N), math.sin(-math.pi * (2 * (k + t) + 1) / N)) for t in (0, 1)]
        oih = [0.5 / w for w in om]
        skr, ski = load("spec", k), load("spec", M + k)
        rr, ri = load("spec", M - 2 - k), load("spec", 2 * M - 2 - k)
        smr = revlanes(rr)
        smi = neg(revlanes(ri))
        er = v(); emit(f"    let {er} = f64x2_mul(f64x2_add({skr}, {smr}), half_c);")
        ei = v(); emit(f"    let {ei} = f64x2_mul(f64x2_add({ski}, {smi}), half_c);")
        dr, di = sub(skr, smr), sub(ski, smi)
        orr, oii = cmul_const(dr, di, oih[0], oih[1])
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
        cr, ci = cmul_const(rv, iv, un[0], un[1])
        for val, off in ((cr, 0), (ci, 1)):
            q = v(); emit(f"    let {q} = f64x2_nearest(f64x2_mul({val}, inv64));")
            r_ = v(); emit(f"    let {r_} = f64x2_nearest(f64x2_sub({val}, f64x2_mul({q}, two64)));")
            e0, e1 = v(), v()
            emit(f"    let {e0} = f64x2_extract_lane::<0>({r_}) as i64 as u64;")
            emit(f"    let {e1} = f64x2_extract_lane::<1>({r_}) as i64 as u64;")
            emit(f"    *out.add({2 * j + off}) = (*out.add({2 * j + off})).wrapping_add({e0});")
            emit(f"    *out.add({2 * j + 2 + off}) = (*out.add({2 * j + 2 + off})).wrapping_add({e1});")
    emit("}")
    print("\n".join(lines))
    print()

def emit_ksmac_x(n, levels):
    """All `levels` ks rows of one input coordinate in one pass: the accumulator
    load/store amortizes across the levels; zero digits just multiply by zero."""
    _ctr[0] = 0
    lines.clear()
    emit(f"/// Fused key-switch column MAC for n={n}, ℓ={levels}: one accumulator pass")
    emit(f"/// applies all {levels} rows of one input coordinate — `a[i] -= Σ_l d_l·r_l[i]`.")
    emit(f"/// Zero digits multiply by zero (no data-dependent branches).")
    emit(f"/// SAFETY: a has {n} u64; rows has {levels}·{n} contiguous u64; d has {levels}; +simd128.")
    emit(f"pub unsafe fn ks_mac{n}_x{levels}(a: *mut u64, rows: *const u64, d: &[i64; {levels}]) {{")
    for l in range(levels):
        emit(f"    let d{l} = i64x2_splat(d[{l}]);")
    for o in range(0, n, 2):
        av = load("a", o)
        acc = av
        for l in range(levels):
            rv = load("rows", l * n + o)
            t = v(); emit(f"    let {t} = i64x2_sub({acc}, i64x2_mul({rv}, d{l}));")
            acc = t
        emit(f"    v128_store(a.add({o}) as *mut v128, {acc});")
    emit("}")
    print("\n".join(lines))
    print()

def emit_ksmac(n):
    _ctr[0] = 0
    lines.clear()
    emit(f"/// Straight-line key-switch row MAC for n={n}: `a[i] -= d·r[i]` (wrapping),")
    emit(f"/// two lanes per step, every offset literal.")
    emit(f"/// SAFETY: a and r have {n} u64; +simd128.")
    emit(f"pub unsafe fn ks_mac{n}(a: *mut u64, r: *const u64, d: u64) {{")
    emit("    let dv = i64x2_splat(d as i64);")
    for o in range(0, n, 2):
        rv = load("r", o)
        av = load("a", o)
        emit(f"    v128_store(a.add({o}) as *mut v128, i64x2_sub({av}, i64x2_mul({rv}, dv)));")
    emit("}")
    print("\n".join(lines))
    print()

print("//! GENERATED by fftgen.py — do not edit by hand; regenerate instead:")
print("//!   python3 src/algorithm/fftgen.py > src/algorithm/fft_gen.rs")
print("//!")
print("//! Fully-unrolled M=128 negacyclic-FFT kernels for the scored wasm build: every")
print("//! address is a literal, every twiddle a v128 constant, the bit-reversal wired")
print("//! into the emitted indices, scratch in non-escaping locals (SSA-promoted).")
print("//! See fftgen.py for the structure.")
print("#![allow(clippy::all)]")
print('#![cfg(target_arch = "wasm32")]')
print("use core::arch::wasm32::*;")
print()
emit_fwd()
emit_fwd(mac_rows=7, first=True)
emit_fwd(mac_rows=7, first=False)
emit_inv()
emit_ksmac(600)
emit_ksmac_x(600, 10)
