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
PBS_BASELOG = 22  # single-level gadget base (must match params().pbs_baselog)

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

HALF = 64  # slots: position t (lane 0) and t+64 (lane 1) share slot t; f64 offset = 2t

S2 = 0.7071067811865476  # 1/sqrt(2)

def rev6(j):
    return rev(j, 6)

def is1(w):
    return abs(w - 1) < 1e-12

def cmul_splat(xr, xi, w):
    """Multiply vector (xr, xi) by the scalar complex w (same twiddle in both lanes),
    with specialization: w=1 free; w=±i one neg; w=(±1±i)/√2 two addsub + two muls;
    generic 6-op cmul otherwise. Returns (re, im) SSA names."""
    re_, im_ = w.real, w.imag
    def close(a, b):
        return abs(a - b) < 1e-12
    if close(re_, 1) and close(im_, 0):
        return xr, xi
    if close(re_, -1) and close(im_, 0):
        return neg(xr), neg(xi)
    if close(re_, 0) and close(im_, -1):  # (a+bi)(-i) = b - ai
        return xi, neg(xr)
    if close(re_, 0) and close(im_, 1):  # (a+bi)(i) = -b + ai
        return neg(xi), xr
    if close(abs(re_), S2) and close(abs(im_), S2):
        sr = 1 if re_ > 0 else -1
        si = 1 if im_ > 0 else -1
        # re' = S2·(sr·a − si·b) ; im' = S2·(si·a + sr·b)
        if (sr, si) == (1, 1):
            t1, t2 = sub(xr, xi), add(xr, xi)
        elif (sr, si) == (1, -1):
            t1, t2 = add(xr, xi), sub(xi, xr)
        elif (sr, si) == (-1, 1):
            t1, t2 = neg(add(xr, xi)), sub(xr, xi)
        else:  # (-1, -1)
            t1, t2 = sub(xi, xr), neg(add(xr, xi))
        pr = v(); emit(f"    let {pr} = f64x2_mul({t1}, s2v);")
        pi = v(); emit(f"    let {pi} = f64x2_mul({t2}, s2v);")
        return pr, pi
    wr, wi = v(), v()
    emit(f"    let {wr} = {vconst(re_, re_)};")
    emit(f"    let {wi} = {vconst(im_, im_)};")
    pr, pi = v(), v()
    emit(f"    let {pr} = f64x2_sub(f64x2_mul({xr}, {wr}), f64x2_mul({xi}, {wi}));")
    emit(f"    let {pi} = f64x2_add(f64x2_mul({xr}, {wi}), f64x2_mul({xi}, {wr}));")
    return pr, pi

def needs_s2(sgn):
    """True if any twiddle in the vertical stages / cross stage hits the (±1±i)/√2 form."""
    return True  # h=4 j=1.. always includes ω_8 = (1−i)/√2

def h1_butterfly(vals, forward):
    """Twiddle-free h=1 radix-4 butterfly on 4 in-register slot values
    [(ar,ai),(br,bi),(cr,ci),(dr,di)]; returns 4 output (re,im) pairs."""
    (ar, ai), (br, bi), (cr, ci), (dr, di) = vals
    apr, api = add(ar, br), add(ai, bi)
    bpr, bpi = sub(ar, br), sub(ai, bi)
    cpr, cpi = add(cr, dr), add(ci, di)
    dpr, dpi = sub(cr, dr), sub(ci, di)
    if forward:
        fr, fi = dpi, neg(dpr)
    else:
        fr, fi = neg(dpi), dpr
    return [
        (add(apr, cpr), add(api, cpi)),
        (add(bpr, fr), add(bpi, fi)),
        (sub(apr, cpr), sub(api, cpi)),
        (sub(bpr, fr), sub(bpi, fi)),
    ]

def sr_fft(xs, forward):
    """Recursive split-radix DFT over SSA values (list of (re, im) v128 names, both
    vertical lanes transformed simultaneously). Natural-order input and output —
    strided recursion is free symbol shuffling, no bit-reversal anywhere. Twiddles
    are splat constants specialized by cmul_splat (1, ±i, (±1±i)/√2, generic)."""
    n = len(xs)
    if n == 1:
        return xs
    if n == 2:
        (ar, ai), (br, bi) = xs
        return [(add(ar, br), add(ai, bi)), (sub(ar, br), sub(ai, bi))]
    sgn = 1.0 if forward else -1.0
    u = sr_fft(xs[0::2], forward)
    z = sr_fft(xs[1::4], forward)
    zp = sr_fft(xs[3::4], forward)
    q = n // 4
    X = [None] * n
    for k in range(q):
        w1 = wexp(k, n, sgn)
        w3 = wexp(3 * k, n, sgn)
        t1r, t1i = cmul_splat(z[k][0], z[k][1], w1)
        t2r, t2i = cmul_splat(zp[k][0], zp[k][1], w3)
        ar_, ai_ = add(t1r, t2r), add(t1i, t2i)
        dr_, di_ = sub(t1r, t2r), sub(t1i, t2i)
        if forward:
            br_, bi_ = di_, neg(dr_)  # b = −i·(t1 − t2)
        else:
            br_, bi_ = neg(di_), dr_  # b = +i·(t1 − t2)
        X[k] = (add(u[k][0], ar_), add(u[k][1], ai_))
        X[k + 2 * q] = (sub(u[k][0], ar_), sub(u[k][1], ai_))
        X[k + q] = (add(u[k + q][0], br_), add(u[k + q][1], bi_))
        X[k + 3 * q] = (sub(u[k + q][0], br_), sub(u[k + q][1], bi_))
    return X

def emit_cross_ssa(X, forward, dst_re="nre", dst_im="nim"):
    """Final radix-2 stage across the lanes, reading the split-radix SSA outputs
    directly (no slot buffer): bins (t, t+1) and (t+64, t+65) per pair."""
    sgn = 1.0 if forward else -1.0
    for t in range(0, HALF, 2):
        w = [wexp(t + u_, 2 * HALF, sgn) for u_ in (0, 1)]
        v0r, v0i = X[t]
        v1r, v1i = X[t + 1]
        er = v(); emit(f"    let {er} = i64x2_shuffle::<0, 2>({v0r}, {v1r});")
        orr = v(); emit(f"    let {orr} = i64x2_shuffle::<1, 3>({v0r}, {v1r});")
        ei = v(); emit(f"    let {ei} = i64x2_shuffle::<0, 2>({v0i}, {v1i});")
        oi = v(); emit(f"    let {oi} = i64x2_shuffle::<1, 3>({v0i}, {v1i});")
        br, bi = cmul_const(orr, oi, w[0], w[1])
        store(dst_re, t, add(er, br)); store(dst_im, t, add(ei, bi))
        store(dst_re, t + HALF, sub(er, br)); store(dst_im, t + HALF, sub(ei, bi))

def emit_vstages(forward, skip_h1=False):
    """Radix-4 stages of the two half-size (M=64) FFTs, lanes = (t, t+64),
    identical splat twiddles in both lanes: pure vertical SIMD, zero shuffles.
    With skip_h1, the h=1 stage is assumed fused into the producer."""
    sgn = 1.0 if forward else -1.0
    for h in ((4, 16) if skip_h1 else (1, 4, 16)):
        for base in range(0, HALF, 4 * h):
            for j in range(h):
                wa = wexp(j, 2 * h, sgn)
                w0 = wexp(j, 4 * h, sgn)
                i0, i1, i2, i3 = base + j, base + j + h, base + j + 2 * h, base + j + 3 * h
                ar, ai = load("re", 2 * i0), load("im", 2 * i0)
                br, bi = load("re", 2 * i1), load("im", 2 * i1)
                cr, ci = load("re", 2 * i2), load("im", 2 * i2)
                dr, di = load("re", 2 * i3), load("im", 2 * i3)
                wbr, wbi = cmul_splat(br, bi, wa)
                wdr, wdi = cmul_splat(dr, di, wa)
                apr, api = add(ar, wbr), add(ai, wbi)
                bpr, bpi = sub(ar, wbr), sub(ai, wbi)
                cpr, cpi = add(cr, wdr), add(ci, wdi)
                dpr, dpi = sub(cr, wdr), sub(ci, wdi)
                er, ei = cmul_splat(cpr, cpi, w0)
                gr, gi = cmul_splat(dpr, dpi, w0)
                if sgn > 0:
                    fr, fi = gi, neg(gr)
                else:
                    fr, fi = neg(gi), gr
                store("re", 2 * i0, add(apr, er)); store("im", 2 * i0, add(api, ei))
                store("re", 2 * i2, sub(apr, er)); store("im", 2 * i2, sub(api, ei))
                store("re", 2 * i1, add(bpr, fr)); store("im", 2 * i1, add(bpi, fi))
                store("re", 2 * i3, sub(bpr, fr)); store("im", 2 * i3, sub(bpi, fi))

def emit_cross(forward, dst_re="nre", dst_im="nim"):
    """Final radix-2 stage across the lanes: bins (t, t+64) from slots t. Two slots per
    iteration so the lane deinterleave costs 4 shuffles for 4 output bins, and both
    natural-order output pairs are contiguous v128 stores."""
    sgn = 1.0 if forward else -1.0
    for t in range(0, HALF, 2):
        w = [wexp(t + u, 2 * HALF, sgn) for u in (0, 1)]
        v0r, v0i = load("re", 2 * t), load("im", 2 * t)
        v1r, v1i = load("re", 2 * t + 2), load("im", 2 * t + 2)
        er = v(); emit(f"    let {er} = i64x2_shuffle::<0, 2>({v0r}, {v1r});")
        orr = v(); emit(f"    let {orr} = i64x2_shuffle::<1, 3>({v0r}, {v1r});")
        ei = v(); emit(f"    let {ei} = i64x2_shuffle::<0, 2>({v0i}, {v1i});")
        oi = v(); emit(f"    let {oi} = i64x2_shuffle::<1, 3>({v0i}, {v1i});")
        br, bi = cmul_const(orr, oi, w[0], w[1])
        store(dst_re, t, add(er, br)); store(dst_im, t, add(ei, bi))
        store(dst_re, t + HALF, sub(er, br)); store(dst_im, t + HALF, sub(ei, bi))

def emit_fwd(mac_rows=None, first=False):
    """Forward pipeline in the vertical layout: pack (natural digits → slots), three
    vertical radix-4 stages, cross radix-2 into natural bins, untangle (+ optional fused
    row MAC)."""
    _ctr[0] = 0
    lines.clear()
    if mac_rows is None:
        emit("/// Forward transform of gadget digits (integral values carried as f64):")
        emit("/// vertical-lane pack, two half-size FFTs in the SIMD lanes, cross stage,")
        emit("/// negacyclic untangle into split-format `spec` (length 2M).")
        emit("pub unsafe fn fwd128(coeffs: &[f64; 256], spec: &mut [f64; 256]) {")
        emit("    let spec = spec.as_mut_ptr();")
    else:
        variant = "first" if first else "add"
        emit(f"/// Forward FFT fused with the {mac_rows}-row MAC: the untangled spectrum never")
        emit(f"/// materializes — each spectral pair feeds the row MACs in SSA.")
        emit(f"/// `{variant}` {'overwrites' if first else 'accumulates into'} the flattened accumulators.")
        emit(f"/// SAFETY: coeffs 256 f64 (integral digits); rows/accs flattened {mac_rows}×256 f64; +simd128.")
        emit(f"pub unsafe fn fwd_mac{mac_rows}_{variant}128(coeffs: &[f64; 256], rows: *const f64, accs: *mut f64) {{")
    emit("    let mut nre_buf = [0.0f64; 128];")
    emit("    let mut nim_buf = [0.0f64; 128];")
    emit("    let nre = nre_buf.as_mut_ptr();")
    emit("    let nim = nim_buf.as_mut_ptr();")
    emit("    let coeffs = coeffs.as_ptr();")
    emit(f"    let s2v = f64x2_splat({fl(S2)});")
    # Natural-order pack straight into the split-radix SSA transform.
    xs = []
    for t in range(HALF):
        tw = [complex(math.cos(-math.pi * (2 * t + u) / M), math.sin(-math.pi * (2 * t + u) / M)) for u in (0, 1)]
        v0 = load("coeffs", 4 * t)
        v1 = load("coeffs", 4 * t + 2)
        cr = v(); emit(f"    let {cr} = i64x2_shuffle::<0, 2>({v0}, {v1});")
        ci = v(); emit(f"    let {ci} = i64x2_shuffle::<1, 3>({v0}, {v1});")
        xs.append(cmul_const(cr, ci, tw[0], tw[1]))
    X = sr_fft(xs, forward=True)
    emit_cross_ssa(X, forward=True)
    # Conjugate-pair untangle: spec[k] = e + p, spec[M−1−k] = conj(e − p) with
    # e = ½(c_k + conj c_{M−1−k}), p = ω'_k·(c_k − conj c_{M−1−k}), ω' = −i·ω/2 folded
    # into the constant — each pair computed once, both outputs stored.
    emit("    let half_c = f64x2_splat(0.5f64);")
    for k in range(0, HALF, 2):
        kb = M - 2 - k  # partner group (natural order)
        om = [complex(math.cos(-math.pi * (2 * (k + t) + 1) / N), math.sin(-math.pi * (2 * (k + t) + 1) / N)) for t in (0, 1)]
        omp = [w * complex(0.0, -0.5) for w in om]  # −i·ω/2
        ckr, cki = load("nre", k), load("nim", k)
        rr, ri = load("nre", kb), load("nim", kb)
        cmr = revlanes(rr)
        cmi = revlanes(ri)
        # u = c_k + conj(c_m); w = c_k − conj(c_m)  (conj folded into the ± of the im part)
        ur = add(ckr, cmr)
        ui = sub(cki, cmi)
        wr = sub(ckr, cmr)
        wi = add(cki, cmi)
        pr, pi = cmul_const(wr, wi, omp[0], omp[1])
        hur = v(); emit(f"    let {hur} = f64x2_mul({ur}, half_c);")
        hui = v(); emit(f"    let {hui} = f64x2_mul({ui}, half_c);")
        xr, xi = add(hur, pr), add(hui, pi)          # bins (k, k+1)
        sbr_ = sub(hur, pr)
        sbi_ = sub(hui, pi)
        ybr = revlanes(sbr_)                          # bins (kb, kb+1) natural
        ybi = neg(revlanes(sbi_))
        if mac_rows is None:
            store("spec", k, xr)
            store("spec", M + k, xi)
            store("spec", kb, ybr)
            store("spec", M + kb, ybi)
        else:
            for grp, gr_, gi_ in ((k, xr, xi), (kb, ybr, ybi)):
                for r_ in range(mac_rows):
                    ro = r_ * 2 * M + grp
                    yr, yi = load("rows", ro), load("rows", M + ro)
                    prr = v(); emit(f"    let {prr} = f64x2_sub(f64x2_mul({gr_}, {yr}), f64x2_mul({gi_}, {yi}));")
                    pii = v(); emit(f"    let {pii} = f64x2_add(f64x2_mul({gr_}, {yi}), f64x2_mul({gi_}, {yr}));")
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

def emit_fwd_ext(negated):
    """Forward FFT with the gadget digit extraction fused into the pack step: the
    rotated values are a contiguous window `rot` into the [−acc | acc] extension
    buffer, the direct values sit at literal offset 256 in `ext`. `negated` folds the
    r ≥ N sign flip into the scale constant (digits of −(w+c))."""
    _ctr[0] = 0
    lines.clear()
    var = "b" if negated else "a"
    emit(f"/// Forward FFT with inline digit extraction ({'r ≥ N: negated window' if negated else 'r < N'}):")
    emit(f"/// digits of (rot − acc) are computed in the pack step from the [−acc|acc]")
    emit(f"/// extension buffer — no digit buffer, no separate decompose pass.")
    emit(f"/// SAFETY: ext 512 f64 ([−acc|acc]); rot points into ext with 256 readable; +simd128.")
    emit(f"pub unsafe fn fwd_ext_{var}128(ext: *const f64, p1_e: usize, p1_o: usize, p2_e: usize, p2_o: usize, spec: &mut [f64; 256]) {{")
    emit("    let spec = spec.as_mut_ptr();")
    emit("    let rot_e = ext.add(p1_e);")
    emit("    let rot_o = ext.add(p1_o);")
    emit("    let c_e = ext.add(p2_e);")
    emit("    let c_o = ext.add(p2_o);")
    emit("    let mut nre_buf = [0.0f64; 128];")
    emit("    let mut nim_buf = [0.0f64; 128];")
    emit("    let nre = nre_buf.as_mut_ptr();")
    emit("    let nim = nim_buf.as_mut_ptr();")
    emit(f"    let s2v = f64x2_splat({fl(S2)});")
    # digits = round(frac(p1 − p2)·B): the caller swaps p1/p2 for the r ≥ N sign
    # (round(−x) = −round(x), bit-exact), so B is a compile-time constant.
    emit(f"    let basev = f64x2_splat({fl(2 ** PBS_BASELOG)}); // B = 2^pbs_baselog (sign via p1/p2 swap)")
    xs = []
    for t in range(HALF):
        tw = [complex(math.cos(-math.pi * (2 * t + u) / M), math.sin(-math.pi * (2 * t + u) / M)) for u in (0, 1)]
        digs = []
        for arr_r, arr_c in (("rot_e", "c_e"), ("rot_o", "c_o")):
            rv = load(arr_r, 2 * t)
            cv = load(arr_c, 2 * t)
            # Torus-scale accumulator: (rot − c) IS the mod-1-able value, no ·2^-64.
            # The r ≥ N variant folds its sign into the (−base) scale constant; the
            # variant here only selects operand association for exact parity with it.
            t0 = v(); emit(f"    let {t0} = f64x2_sub({rv}, {cv});")
            y = v(); emit(f"    let {y} = f64x2_sub({t0}, f64x2_nearest({t0}));")
            d = v(); emit(f"    let {d} = f64x2_nearest(f64x2_mul({y}, basev));")
            digs.append(d)
        xs.append(cmul_const(digs[0], digs[1], tw[0], tw[1]))
    X = sr_fft(xs, forward=True)
    emit_cross_ssa(X, forward=True)
    emit("    let half_c = f64x2_splat(0.5f64);")
    for k in range(0, HALF, 2):
        kb = M - 2 - k
        om = [complex(math.cos(-math.pi * (2 * (k + u) + 1) / N), math.sin(-math.pi * (2 * (k + u) + 1) / N)) for u in (0, 1)]
        omp = [w * complex(0.0, -1.0) for w in om]  # −iω: ½ folded into the untwist
        ckr, cki = load("nre", k), load("nim", k)
        rr, ri = load("nre", kb), load("nim", kb)
        cmr = revlanes(rr)
        cmi = revlanes(ri)
        ur = add(ckr, cmr)
        ui = sub(cki, cmi)
        wr = sub(ckr, cmr)
        wi = add(cki, cmi)
        pr, pi = cmul_const(wr, wi, omp[0], omp[1])
        xr, xi = add(ur, pr), add(ui, pi)                      # 2×spec
        sbr_ = sub(ur, pr)
        sbi_ = sub(ui, pi)
        ybr = revlanes(sbr_)
        ybi = neg(revlanes(sbi_))
        store("spec", k, xr)
        store("spec", M + k, xi)
        store("spec", kb, ybr)
        store("spec", M + kb, ybi)
    emit("}")
    print("\n".join(lines))
    print()

def emit_fwd7_mac(kp1):
    """The whole CMux forward half in one kernel: 7 forward pipelines (digit extraction
    from the extension buffers, vertical stages, cross), then a merged conj-pair
    untangle whose spectra feed BOTH bin-groups' MACs straight from registers — the
    spectrum buffer between forward and MAC disappears. Variant selection is runtime:
    `c_off` picks the direct copy (256) or negated copy (0), `base` carries the digit
    sign (see fwd_ext)."""
    _ctr[0] = 0
    lines.clear()
    emit(f"/// Fused 7×(forward FFT with inline digit extraction) + {kp1}×{kp1} MAC:")
    emit(f"/// the untangled spectra never leave registers. rot/c windows per component")
    emit(f"/// are runtime bases; every other address is a literal.")
    emit(f"/// SAFETY: exts are 512 f64 each; rot window [rot_off, rot_off+256) ⊆ [0,512);")
    emit(f"/// c_off ∈ {{0, 256}}; rows {kp1}·{kp1}×256 f64; accs {kp1}×256 f64; +simd128.")
    emit("#[inline(always)]")
    emit(f"#[allow(clippy::too_many_arguments)]")
    emit(f"pub unsafe fn fwd7_mac128(ext: *const f64, p1_e: usize, p1_o: usize, p2_e: usize, p2_o: usize, rows: *const f64, accs: *mut f64) {{")
    emit(f"    let s2v = f64x2_splat({fl(S2)});")
    emit("    // digits = round(frac(p1 − p2)·B): the caller swaps p1/p2 for the r ≥ N")
    emit("    // sign (round(−x) = −round(x), bit-exact), so B is a plain constant.")
    emit(f"    let basev = f64x2_splat({fl(2 ** PBS_BASELOG)}); // B = 2^pbs_baselog")
    # per-component natural-order buffers after cross
    for i in range(kp1):
        emit(f"    let mut nre{i}_buf = [0.0f64; 128];")
        emit(f"    let mut nim{i}_buf = [0.0f64; 128];")
    for i in range(kp1):
        emit(f"    let re = nre{i}_buf.as_mut_ptr();")  # placeholder replaced below
        break
    lines.pop()  # drop placeholder
    for comp in range(kp1):
        emit(f"    // ---- component {comp}: pack+digits+h1, h4, h16, cross ----")
        emit(f"    {{")
        emit(f"    let rot_e = ext.add(p1_e + {512 * comp});")
        emit(f"    let rot_o = ext.add(p1_o + {512 * comp});")
        emit(f"    let c_e = ext.add(p2_e + {512 * comp});")
        emit(f"    let c_o = ext.add(p2_o + {512 * comp});")
        emit(f"    let nre = nre{comp}_buf.as_mut_ptr();")
        emit(f"    let nim = nim{comp}_buf.as_mut_ptr();")
        xs = []
        for t in range(HALF):
            tw = [complex(math.cos(-math.pi * (2 * t + u) / M), math.sin(-math.pi * (2 * t + u) / M)) for u in (0, 1)]
            # Split layout: even/odd coefficient arrays — the digit vectors ARE the
            # (even, odd) z-components directly, no deinterleave shuffles.
            digs = []
            for arr_r, arr_c in (("rot_e", "c_e"), ("rot_o", "c_o")):
                rv = load(arr_r, 2 * t)
                cv = load(arr_c, 2 * t)
                t0 = v(); emit(f"    let {t0} = f64x2_sub({rv}, {cv});")
                y = v(); emit(f"    let {y} = f64x2_sub({t0}, f64x2_nearest({t0}));")
                d = v(); emit(f"    let {d} = f64x2_nearest(f64x2_mul({y}, basev));")
                digs.append(d)
            xs.append(cmul_const(digs[0], digs[1], tw[0], tw[1]))
        X = sr_fft(xs, forward=True)
        emit_cross_ssa(X, forward=True)
        emit(f"    }}")
    # merged conj-pair untangle + dual-group MAC
    emit(f"    // ---- merged untangle + MAC: pair (k, kb) feeds both bin groups ----")
    for k in range(0, HALF, 2):
        kb = M - 2 - k
        om = [complex(math.cos(-math.pi * (2 * (k + u) + 1) / N), math.sin(-math.pi * (2 * (k + u) + 1) / N)) for u in (0, 1)]
        omp = [w * complex(0.0, -1.0) for w in om]  # −iω: ½ folded into the untwist
        specsA = []
        specsB = []
        for comp in range(kp1):
            ckr = v(); emit(f"    let {ckr} = v128_load(nre{comp}_buf.as_ptr().add({k}) as *const v128);")
            cki = v(); emit(f"    let {cki} = v128_load(nim{comp}_buf.as_ptr().add({k}) as *const v128);")
            rr = v(); emit(f"    let {rr} = v128_load(nre{comp}_buf.as_ptr().add({kb}) as *const v128);")
            ri = v(); emit(f"    let {ri} = v128_load(nim{comp}_buf.as_ptr().add({kb}) as *const v128);")
            cmr = revlanes(rr)
            cmi = revlanes(ri)
            ur = add(ckr, cmr)
            ui = sub(cki, cmi)
            wr = sub(ckr, cmr)
            wi = add(cki, cmi)
            pr, pi = cmul_const(wr, wi, omp[0], omp[1])
            specsA.append((add(ur, pr), add(ui, pi)))          # 2×spec
            sbr_ = sub(ur, pr)
            sbi_ = sub(ui, pi)
            # B-group imag carries an IMPLICIT negation (conjugate mirror) — folded
            # into the MAC's add/sub choice below instead of an f64x2_neg here.
            specsB.append((revlanes(sbr_), revlanes(sbi_)))
        for grp, specs, negi in ((k, specsA, False), (kb, specsB, True)):
            for oc in range(kp1):
                accr, acci = None, None
                for i in range(kp1):
                    ro = (oc * kp1 + i) * 256 + grp
                    xr, xi = specs[i]
                    yr = v(); emit(f"    let {yr} = v128_load(rows.add({ro}) as *const v128);")
                    yi = v(); emit(f"    let {yi} = v128_load(rows.add({ro + 128}) as *const v128);")
                    op_re = "f64x2_add" if negi else "f64x2_sub"
                    op_im = "f64x2_sub" if negi else "f64x2_add"
                    prr = v(); emit(f"    let {prr} = {op_re}(f64x2_mul({xr}, {yr}), f64x2_mul({xi}, {yi}));")
                    pii = v(); emit(f"    let {pii} = {op_im}(f64x2_mul({xr}, {yi}), f64x2_mul({xi}, {yr}));")
                    if accr is None:
                        accr, acci = prr, pii
                    else:
                        nr = v(); emit(f"    let {nr} = f64x2_add({accr}, {prr});")
                        ni = v(); emit(f"    let {ni} = f64x2_add({acci}, {pii});")
                        accr, acci = nr, ni
                emit(f"    v128_store(accs.add({oc * 256 + grp}) as *mut v128, {accr});")
                emit(f"    v128_store(accs.add({oc * 256 + 128 + grp}) as *mut v128, {acci});")
    emit("}")
    print("\n".join(lines))
    print()

def emit_inv(upper_only=False, overwrite=False):
    """Inverse pipeline in the vertical layout: omega-manip writes straight to slots
    (rev7(k+1) = rev7(k)+64 — the output pair IS one slot, plain v128 stores, no
    lane-extract scatter), vertical stages, cross stage to natural order, untwist +
    f64 accumulate. `upper_only` skips the −acc mirror (final CMux: never read again)."""
    _ctr[0] = 0
    lines.clear()
    if overwrite:
        emit("/// First-CMux inverse for mask components: the accumulator is known-zero,")
        emit("/// so both copies are STORED (no loads, no adds) — and stale scratch from a")
        emit("/// previous bootstrap needs no zeroing pass at all.")
        emit("pub unsafe fn inv_set128(spec: &[f64; 256], out: &mut [f64; 512]) {")
    elif upper_only:
        emit("/// Final-CMux inverse: accumulates only the true (upper) copy — the −acc")
        emit("/// mirror is never read after the last rotation.")
        emit("pub unsafe fn inv_add_last128(spec: &[f64; 256], out: &mut [f64; 512]) {")
    else:
        emit("/// Inverse of split-format `spec` accumulated into the [−acc | acc] extension")
        emit("/// accumulator: `out[256+j] += coeff_j`, `out[j] -= coeff_j` — both copies kept")
        emit("/// current so the forward can read any rotation as one contiguous window.")
        emit("pub unsafe fn inv_add128(spec: &[f64; 256], out: &mut [f64; 512]) {")
    emit("    let mut nre_buf = [0.0f64; 128];")
    emit("    let mut nim_buf = [0.0f64; 128];")
    emit("    let nre = nre_buf.as_mut_ptr();")
    emit("    let nim = nim_buf.as_mut_ptr();")
    emit("    let spec = spec.as_ptr();")
    emit("    let out = out.as_mut_ptr();")
    emit(f"    let s2v = f64x2_splat({fl(S2)});")
    emit("    let half_c = f64x2_splat(0.5f64);")
    # Conjugate-pair omega-manip feeding the split-radix inverse directly in SSA:
    # pair k produces xs[k/2] (bins k, k+1) and xs[63−k/2] (bins 126−k, 127−k) — no
    # bit-reversed scatter, no slot buffer, no separate stage passes.
    xs = [None] * HALF
    for k in range(0, HALF, 2):
        kb = M - 2 - k
        om = [complex(math.cos(-math.pi * (2 * (k + u) + 1) / N), math.sin(-math.pi * (2 * (k + u) + 1) / N)) for u in (0, 1)]
        oip = [complex(0.0, 1.0) / w for w in om]  # i/ω: ½ folded into the untwist
        skr, ski = load("spec", k), load("spec", M + k)
        rr, ri = load("spec", kb), load("spec", M + kb)
        smr = revlanes(rr)
        smi = revlanes(ri)
        ur = add(skr, smr)
        ui = sub(ski, smi)
        wr = sub(skr, smr)
        wi = add(ski, smi)
        pr, pi = cmul_const(wr, wi, oip[0], oip[1])
        xs[k // 2] = (add(ur, pr), add(ui, pi))                # 2×buf
        br_ = sub(ur, pr)
        bi_ = sub(ui, pi)
        obr = revlanes(br_)
        obi = neg(revlanes(bi_))
        xs[kb // 2] = (obr, obi)
    X = sr_fft(xs, forward=False)
    emit_cross_ssa(X, forward=False)
    for j in range(0, M, 2):
        tw = [complex(math.cos(-math.pi * (j + t) / M), math.sin(-math.pi * (j + t) / M)) for t in (0, 1)]
        un = [w.conjugate() / (4 * M) for w in tw]  # absorbs the 2×·2× pipeline scale
        rv, iv = load("nre", j), load("nim", j)
        cr, ci = cmul_const(rv, iv, un[0], un[1])
        # Split [E|O] layout: cr = even coeffs (2j, 2j+2) → E[128+j]; ci = odd → O[128+j].
        # No interleave shuffles; mirrors at E[j]/O[j].
        if overwrite:
            store("out", 128 + j, cr)
            store("out", 256 + 128 + j, ci)
            store("out", j, neg(cr))
            store("out", 256 + j, neg(ci))
        else:
            o0 = load("out", 128 + j)
            store("out", 128 + j, add(o0, cr))
            o1 = load("out", 256 + 128 + j)
            store("out", 256 + 128 + j, add(o1, ci))
            if not upper_only:
                n0 = load("out", j)
                store("out", j, sub(n0, cr))
                n1 = load("out", 256 + j)
                store("out", 256 + j, sub(n1, ci))
    emit("}")
    print("\n".join(lines))
    print()

def emit_megamac(kp1):
    """One MAC pass per spectral bin-pair for the whole CMux: loads the 7 digit spectra
    once per bin, keeps all (k+1) output accumulators in SSA registers, so accumulator
    memory round-trips vanish. `specs` is kp1×2M flattened (component-major), `rows` the
    flat GGSW [(i·kp1+oc)·2M], `accs` kp1×2M flattened — all literal offsets inside the
    k-loop body."""
    _ctr[0] = 0
    lines.clear()
    emit(f"/// Fused {kp1}×{kp1} spectral MAC for one CMux: per bin-pair, {kp1} spectrum loads feed")
    emit(f"/// all {kp1} output columns with accumulators in registers (no acc load/store).")
    emit(f"/// SAFETY: specs/accs {kp1}×256 f64 flattened; rows {kp1}·{kp1}×256 f64; +simd128.")
    emit(f"pub unsafe fn mac{kp1}x{kp1}_128(specs: *const f64, rows: *const f64, accs: *mut f64) {{")
    for k in range(64):
        ko = k * 2
        svars = []
        for i in range(kp1):
            sr = v(); emit(f"    let {sr} = v128_load(specs.add({i * 256 + ko}) as *const v128);")
            si = v(); emit(f"    let {si} = v128_load(specs.add({i * 256 + 128 + ko}) as *const v128);")
            svars.append((sr, si))
        for oc in range(kp1):
            accr, acci = None, None
            for i in range(kp1):
                ro = (oc * kp1 + i) * 256 + ko
                yr = v(); emit(f"    let {yr} = v128_load(rows.add({ro}) as *const v128);")
                yi = v(); emit(f"    let {yi} = v128_load(rows.add({ro + 128}) as *const v128);")
                xr, xi = svars[i]
                prr = v(); emit(f"    let {prr} = f64x2_sub(f64x2_mul({xr}, {yr}), f64x2_mul({xi}, {yi}));")
                pii = v(); emit(f"    let {pii} = f64x2_add(f64x2_mul({xr}, {yi}), f64x2_mul({xi}, {yr}));")
                if accr is None:
                    accr, acci = prr, pii
                else:
                    nr = v(); emit(f"    let {nr} = f64x2_add({accr}, {prr});")
                    ni = v(); emit(f"    let {ni} = f64x2_add({acci}, {pii});")
                    accr, acci = nr, ni
            emit(f"    v128_store(accs.add({oc * 256 + ko}) as *mut v128, {accr});")
            emit(f"    v128_store(accs.add({oc * 256 + 128 + ko}) as *mut v128, {acci});")
    emit("}")
    print("\n".join(lines))
    print()

def emit_mac_first(kp1):
    """First-CMux MAC: the accumulator mask is all-zero, so only the body component
    (i = kp1−1) has nonzero digits — one spectrum drives all kp1 output columns,
    overwriting the accumulators."""
    _ctr[0] = 0
    lines.clear()
    i = kp1 - 1
    emit(f"/// First-CMux MAC: only the body spectrum (component {i}) is nonzero; its")
    emit(f"/// {kp1} row products overwrite the accumulators (no zeroing, no adds).")
    emit(f"/// SAFETY: spec 256 f64; rows {kp1}·{kp1}×256 f64; accs {kp1}×256 f64; +simd128.")
    emit(f"pub unsafe fn mac_body{kp1}_128(spec: *const f64, rows: *const f64, accs: *mut f64) {{")
    for k in range(64):
        ko = k * 2
        sr = v(); emit(f"    let {sr} = v128_load(spec.add({ko}) as *const v128);")
        si = v(); emit(f"    let {si} = v128_load(spec.add({128 + ko}) as *const v128);")
        for oc in range(kp1):
            ro = (oc * kp1 + i) * 256 + ko
            yr = v(); emit(f"    let {yr} = v128_load(rows.add({ro}) as *const v128);")
            yi = v(); emit(f"    let {yi} = v128_load(rows.add({ro + 128}) as *const v128);")
            prr = v(); emit(f"    let {prr} = f64x2_sub(f64x2_mul({sr}, {yr}), f64x2_mul({si}, {yi}));")
            pii = v(); emit(f"    let {pii} = f64x2_add(f64x2_mul({sr}, {yi}), f64x2_mul({si}, {yr}));")
            emit(f"    v128_store(accs.add({oc * 256 + ko}) as *mut v128, {prr});")
            emit(f"    v128_store(accs.add({oc * 256 + 128 + ko}) as *mut v128, {pii});")
    emit("}")
    print("\n".join(lines))
    print()

def emit_ksmac_xb(n, levels):
    """Fused key-switch column MAC over rows of length n+1 ([a | b]): one pass applies
    all `levels` rows of one input coordinate to the n `a` lanes AND the body term
    (last element, scalar tail)."""
    _ctr[0] = 0
    lines.clear()
    w = n + 1
    emit(f"/// Fused key-switch column MAC for n={n}, ℓ={levels}, rows of length {w} ([a|b]):")
    emit(f"/// `ab[i] -= Σ_l d_l·r_l[i]` for i<{n}, and the body slot ab[{n}] likewise —")
    emit(f"/// the caller's scalar b-loop disappears into the kernel tail.")
    emit(f"/// SAFETY: ab has {w} u64; rows has {levels}·{w} contiguous u64; +simd128.")
    emit(f"pub unsafe fn ks_mac{n}b_x{levels}(ab: *mut u64, rows: *const u64, d: &[i64; {levels}]) {{")
    for l in range(levels):
        emit(f"    let d{l} = i64x2_splat(d[{l}]);")
    for o in range(0, n, 2):
        av = load("ab", o)
        acc = av
        for l in range(levels):
            rv = load("rows", l * w + o)
            t = v(); emit(f"    let {t} = i64x2_sub({acc}, i64x2_mul({rv}, d{l}));")
            acc = t
        emit(f"    v128_store(ab.add({o}) as *mut v128, {acc});")
    # scalar body tail
    emit(f"    let mut b = *ab.add({n});")
    for l in range(levels):
        emit(f"    b = b.wrapping_sub((d[{l}] as u64).wrapping_mul(*rows.add({l * w + n})));")
    emit(f"    *ab.add({n}) = b;")
    emit("}")
    print("\n".join(lines))
    print()

# ks gadget schedule: five base-4 levels + one base-2 tail level (11 kept bits).
# Row-noise units Σ E[d²] drop 9 → 8 (the tail digit is {−1,0}), a free ~0.09 bits
# of margin; the residual stays σ≈2^55 (2^52-bounded, rounding-centered).
KS_SCHED = [(62, 3, 2), (60, 3, 2), (58, 3, 2), (56, 3, 2), (54, 3, 2), (53, 1, 1)]

# The same schedule in the q' = 2^16 key-switch domain (shifts − 48). The whole
# key-switch runs mod 2^16: the extracted LWE and the ksk rows are centered-rounded
# to u16 (the ksk rows carry a reduced Gaussian so total row noise stays at the
# declared LWE level), and the MAC rides i16x8 — eight coordinates per instruction.
KS_SCHED16 = [(14, 3, 2), (12, 3, 2), (10, 3, 2), (8, 3, 2), (6, 3, 2), (4, 3, 2)]

def emit_ks_widen(n):
    """Unrolled u16 → u64<<48 widen of the key-switch output (the q' → q scale-back):
    a u16 shifted 48 bits lands in the TOP TWO BYTES of the little-endian u64, so one
    byte shuffle against a zero vector produces two finished u64 lanes — 9 ops per 8
    coordinates instead of the 15 of the extend/shift ladder."""
    _ctr[0] = 0
    lines.clear()
    npad = (n + 7) // 8 * 8
    emit(f"/// Unrolled widen of the ks output: out[i] = (ab[i] as u64) << 48, {n} coords —")
    emit(f"/// pure byte shuffles (u16 → top bytes of the u64 lane), no extends, no shifts.")
    emit(f"/// SAFETY: ab {npad} u16 readable; out {n} u64 writable; +simd128.")
    emit(f"pub unsafe fn ks_widen{n}(ab: *const u16, out: *mut u64) {{")
    emit(f"    let z = i64x2_splat(0);")
    full = n // 8
    for i in range(full):
        o = 8 * i
        x = v(); emit(f"    let {x} = v128_load(ab.add({o}) as *const v128);")
        for h in range(4):
            b0, b1, b2, b3 = 4 * h, 4 * h + 1, 4 * h + 2, 4 * h + 3
            y = v()
            emit(f"    let {y} = i8x16_shuffle::<16, 16, 16, 16, 16, 16, {b0}, {b1}, 16, 16, 16, 16, 16, 16, {b2}, {b3}>({x}, z);")
            emit(f"    v128_store(out.add({o + 2 * h}) as *mut v128, {y});")
    for i in range(full * 8, n):
        emit(f"    *out.add({i}) = (*ab.add({i}) as u64) << 48;")
    emit("}")
    print("\n".join(lines))
    print()

def emit_ks_all16(n, levels, coords, blocks):
    """The whole key-switch in ONE kernel over q' = 2^16: an outer block loop with an
    unrolled body — in-kernel i16x8 digit extraction (offset trick incl. the tail
    rounding term), the fused column MAC over block-local [a-rows | b-vec] layout
    (a-rows zero-padded to a multiple of 8; b values oct-major so the body tail
    rides i16x8 as well). Eight u16 lanes per v128 — half the gas of the u32 version."""
    _ctr[0] = 0
    lines.clear()
    total = levels * coords
    npad = (n + 7) // 8 * 8
    bstride = total * npad + total
    emit(f"/// Whole key-switch mod 2^16: {blocks} blocks × ({coords} coords × ℓ={levels}) in one call.")
    emit(f"/// Block layout: [{total} a-rows({npad}, zero-padded from {n}) | b-vec({total}, oct-major)].")
    emit(f"/// Digits are extracted in-kernel (i16x8, offset trick), the b tail is i16x8 too.")
    emit(f"/// SAFETY: ab {npad}+1 u16; ksk {blocks}·{bstride} u16; a_ext {blocks}·{coords} u16; +simd128.")
    emit(f"pub unsafe fn ks_all{n}_u16(ab: *mut u16, ksk: *const u16, a_ext: *const u16, koff: u16) {{")
    FUSE = 8
    emit(f"    let mut d = [0i16; {FUSE * total}];")
    emit(f"    let mut bacc = i16x8_splat(0);")
    emit(f"    for g in 0..{blocks // FUSE}usize {{")
    emit(f"        let dp = d.as_mut_ptr();")
    emit(f"        let koffv = i16x8_splat(koff as i16);")
    emit(f"        let m3 = i16x8_splat(3);")
    emit(f"        let c2 = i16x8_splat(2);")
    emit(f"        let m1 = i16x8_splat(1);")
    emit(f"        let c1 = i16x8_splat(1);")
    for sub in range(FUSE):
        emit(f"        let rows{sub} = ksk.add((g * {FUSE} + {sub}) * {bstride});")
        emit(f"        let av{sub} = a_ext.add((g * {FUSE} + {sub}) * {coords});")
        for o_ in range(coords // 8):
            emit(f"        {{")
            emit(f"            let v = i16x8_add(v128_load(av{sub}.add({8 * o_}) as *const v128), koffv);")
            for lev in range(levels):
                sh, mk, ct_ = KS_SCHED16[lev]
                emit(f"            v128_store(dp.add({sub * total + 8 * (o_ * levels + lev)}) as *mut v128, i16x8_sub(v128_and(u16x8_shr(v, {sh}), m{mk}), c{ct_}));")
            emit(f"        }}")
    # splats for all fused blocks
    for sub in range(FUSE):
        for l in range(total):
            c, lev = divmod(l, levels)
            o_, delta = divmod(c, 8)
            emit(f"        let d{sub}_{l} = i16x8_splat(d[{sub * total + 8 * (o_ * levels + lev) + delta}]);")
    # fused MAC: one ab load/store per chunk covers FUSE blocks' rows
    for o in range(0, npad, 8):
        av2 = load("ab", o)
        acc = av2
        for sub in range(FUSE):
            for l in range(total):
                rv = load(f"rows{sub}", l * npad + o)
                t = v(); emit(f"        let {t} = i16x8_sub({acc}, i16x8_mul({rv}, d{sub}_{l}));")
                acc = t
        emit(f"        v128_store(ab.add({o}) as *mut v128, {acc});")
    # vectorized b tail per fused block
    for sub in range(FUSE):
        emit(f"        let bv{sub} = rows{sub}.add({total * npad});")
    emit(f"        let ddp = d.as_ptr();")
    for sub in range(FUSE):
        for u in range(0, total, 8):
            emit(f"        bacc = i16x8_sub(bacc, i16x8_mul(v128_load(bv{sub}.add({u}) as *const v128), v128_load(ddp.add({sub * total + u}) as *const v128)));")
    emit(f"    }}")
    # horizontal sum of bacc via a pairwise shuffle tree (3 shuffle+add levels +
    # one lane extract) instead of eight extract+add pairs
    emit(f"    let h1 = i16x8_add(bacc, i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(bacc, bacc));")
    emit(f"    let h2 = i16x8_add(h1, i8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11>(h1, h1));")
    emit(f"    let h3 = i16x8_add(h2, i8x16_shuffle::<2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13>(h2, h2));")
    emit(f"    *ab.add({npad}) = (*ab.add({npad})).wrapping_add(i16x8_extract_lane::<0>(h3) as u16);")
    emit("}")
    print("\n".join(lines))
    print()

def emit_ks_all32(n, levels, coords, blocks):
    """The whole key-switch in ONE kernel over q' = 2^32: an outer block loop with an
    unrolled body — in-kernel i32x4 digit extraction (offset trick incl. the tail
    rounding term), the fused column MAC over block-local [a-rows | b-vec] layout
    (a-rows zero-padded to a multiple of 4; b values quad-major so the body tail
    rides i32x4 as well). Four u32 lanes per v128 — half the gas of the u64 version."""
    _ctr[0] = 0
    lines.clear()
    total = levels * coords
    npad = (n + 3) // 4 * 4
    bstride = total * npad + total
    emit(f"/// Whole key-switch mod 2^32: {blocks} blocks × ({coords} coords × ℓ={levels}) in one call.")
    emit(f"/// Block layout: [{total} a-rows({npad}, zero-padded from {n}) | b-vec({total}, quad-major)].")
    emit(f"/// Digits are extracted in-kernel (i32x4, offset trick), the b tail is i32x4 too.")
    emit(f"/// SAFETY: ab {npad}+1 u32; ksk {blocks}·{bstride} u32; a_ext {blocks}·{coords} u32; +simd128.")
    emit(f"pub unsafe fn ks_all{n}_u32(ab: *mut u32, ksk: *const u32, a_ext: *const u32, koff: u32) {{")
    emit(f"    let mut d = [0i32; {total}];")
    emit(f"    let mut bacc = i32x4_splat(0);")
    emit(f"    for g in 0..{blocks}usize {{")
    emit(f"        let rows = ksk.add(g * {bstride});")
    emit(f"        let av = a_ext.add(g * {coords});")
    emit(f"        let dp = d.as_mut_ptr();")
    emit(f"        let koffv = i32x4_splat(koff as i32);")
    emit(f"        let m3 = i32x4_splat(3);")
    emit(f"        let c2 = i32x4_splat(2);")
    emit(f"        let m1 = i32x4_splat(1);")
    emit(f"        let c1 = i32x4_splat(1);")
    for q_ in range(coords // 4):
        emit(f"        {{")
        emit(f"            let v = i32x4_add(v128_load(av.add({4 * q_}) as *const v128), koffv);")
        for lev in range(levels):
            sh, mk, ct_ = KS_SCHED32[lev]
            emit(f"            v128_store(dp.add({4 * (q_ * levels + lev)}) as *mut v128, i32x4_sub(v128_and(u32x4_shr(v, {sh}), m{mk}), c{ct_}));")
        emit(f"        }}")
    # splats: row l = coord c, level lev with c = 4q+delta stored at d[4*(q*levels+lev)+delta]
    for l in range(total):
        c, lev = divmod(l, levels)
        q_, delta = divmod(c, 4)
        emit(f"        let d{l} = i32x4_splat(d[{4 * (q_ * levels + lev) + delta}]);")
    for o in range(0, npad, 4):
        av2 = load("ab", o)
        acc = av2
        for l in range(total):
            rv = load("rows", l * npad + o)
            t = v(); emit(f"        let {t} = i32x4_sub({acc}, i32x4_mul({rv}, d{l}));")
            acc = t
        emit(f"        v128_store(ab.add({o}) as *mut v128, {acc});")
    # vectorized b tail: b_acc -= Σ d_quad · b_quad
    emit(f"        let bv = rows.add({total * npad});")
    emit(f"        let ddp = d.as_ptr();")
    for u in range(0, total, 4):
        emit(f"        bacc = i32x4_sub(bacc, i32x4_mul(v128_load(bv.add({u}) as *const v128), v128_load(ddp.add({u}) as *const v128)));")
    emit(f"    }}")
    emit(f"    let b = (*ab.add({npad}))")
    emit(f"        .wrapping_add(i32x4_extract_lane::<0>(bacc) as u32)")
    emit(f"        .wrapping_add(i32x4_extract_lane::<1>(bacc) as u32)")
    emit(f"        .wrapping_add(i32x4_extract_lane::<2>(bacc) as u32)")
    emit(f"        .wrapping_add(i32x4_extract_lane::<3>(bacc) as u32);")
    emit(f"    *ab.add({npad}) = b;")
    emit("}")
    print("\n".join(lines))
    print()

def emit_ks_all(n, levels, coords, blocks):
    """The whole key-switch in ONE kernel: an outer block loop with an unrolled body —
    in-kernel SIMD digit extraction, the fused column MAC over block-local [a-rows |
    b-vec] layout (b values contiguous pair-major, so the body tail rides i64x2 too)."""
    _ctr[0] = 0
    lines.clear()
    total = levels * coords
    bstride = total * n + total  # 96 a-rows of n + 96 b values
    emit(f"/// Whole key-switch: {blocks} blocks × ({coords} coords × ℓ={levels}) in one call.")
    emit(f"/// Block layout: [{total} a-rows({n}) | b-vec({total}, pair-major)]. Digits are")
    emit(f"/// extracted in-kernel (i64x2, offset trick), the b tail is vectorized.")
    emit(f"/// SAFETY: ab {n}+1 u64; ksk {blocks}·{bstride} u64; a_ext {blocks}·{coords} u64; +simd128.")
    emit(f"pub unsafe fn ks_all{n}(ab: *mut u64, ksk: *const u64, a_ext: *const u64, koff: u64) {{")
    emit(f"    let mut d = [0i64; {total}];")
    emit(f"    let mut bacc = i64x2_splat(0);")
    emit(f"    for g in 0..{blocks}usize {{")
    emit(f"        let rows = ksk.add(g * {bstride});")
    emit(f"        let av = a_ext.add(g * {coords});")
    emit(f"        let dp = d.as_mut_ptr();")
    emit(f"        let koffv = i64x2_splat(koff as i64);")
    emit(f"        let m3 = i64x2_splat(3);")
    emit(f"        let c2 = i64x2_splat(2);")
    emit(f"        let m1 = i64x2_splat(1);")
    emit(f"        let c1 = i64x2_splat(1);")
    for p_ in range(coords // 2):
        emit(f"        {{")
        emit(f"            let v = i64x2_add(v128_load(av.add({2 * p_}) as *const v128), koffv);")
        for lev in range(levels):
            sh, mk, ct_ = KS_SCHED[lev]
            emit(f"            v128_store(dp.add({2 * (p_ * levels + lev)}) as *mut v128, i64x2_sub(v128_and(u64x2_shr(v, {sh}), m{mk}), c{ct_}));")
        emit(f"        }}")
    # splats
    for l in range(total):
        c, lev = divmod(l, levels)
        p_, delta = divmod(c, 2)
        emit(f"        let d{l} = i64x2_splat(d[{2 * (p_ * levels + lev) + delta}]);")
    for o in range(0, n, 2):
        av2 = load("ab", o)
        acc = av2
        for l in range(total):
            rv = load("rows", l * n + o)
            t = v(); emit(f"        let {t} = i64x2_sub({acc}, i64x2_mul({rv}, d{l}));")
            acc = t
        emit(f"        v128_store(ab.add({o}) as *mut v128, {acc});")
    # vectorized b tail: b_acc -= Σ d_pair · b_pair
    emit(f"        let bv = rows.add({total * n});")
    emit(f"        let ddp = d.as_ptr();")
    for u in range(0, total, 2):
        emit(f"        bacc = i64x2_sub(bacc, i64x2_mul(v128_load(bv.add({u}) as *const v128), v128_load(ddp.add({u}) as *const v128)));")
    emit(f"    }}")
    emit(f"    let b = (*ab.add({n})).wrapping_add(i64x2_extract_lane::<0>(bacc) as u64).wrapping_add(i64x2_extract_lane::<1>(bacc) as u64);")
    emit(f"    *ab.add({n}) = b;")
    emit("}")
    print("\n".join(lines))
    print()

def emit_ksmac_xb_batch(n, levels, coords):
    """Multi-coordinate fused ks column MAC over [a|b] rows: one accumulator pass
    applies all `coords`·`levels` rows — the ab load/store amortizes `coords`×."""
    _ctr[0] = 0
    lines.clear()
    w = n + 1
    total = levels * coords
    emit(f"/// Fused key-switch column MAC for n={n}: {coords} coordinates × ℓ={levels} rows")
    emit(f"/// ([a|b] layout) in ONE accumulator pass — ab traffic amortized {coords}×.")
    emit(f"/// SAFETY: ab has {w} u64; rows has {total}·{w} contiguous u64; d has {total}; +simd128.")
    emit(f"pub unsafe fn ks_mac{n}b_x{levels}x{coords}(ab: *mut u64, rows: *const u64, d: &[i64; {total}]) {{")
    # digits arrive pair-major from the SIMD extractor: coord c = 2p+δ, level l
    # lives at d[2·(p·levels + l) + δ]
    for l in range(total):
        c, lev = divmod(l, levels)
        p_, delta = divmod(c, 2)
        emit(f"    let d{l} = i64x2_splat(d[{2 * (p_ * levels + lev) + delta}]);")
    for o in range(0, n, 2):
        av = load("ab", o)
        acc = av
        for l in range(total):
            rv = load("rows", l * w + o)
            t = v(); emit(f"    let {t} = i64x2_sub({acc}, i64x2_mul({rv}, d{l}));")
            acc = t
        emit(f"    v128_store(ab.add({o}) as *mut v128, {acc});")
    emit(f"    let mut b = *ab.add({n});")
    for l in range(total):
        c_, lev_ = divmod(l, levels)
        p2_, delta_ = divmod(c_, 2)
        di_ = 2 * (p2_ * levels + lev_) + delta_
        emit(f"    b = b.wrapping_sub((d[{di_}] as u64).wrapping_mul(*rows.add({l * w + n})));")
    emit(f"    *ab.add({n}) = b;")
    emit("}")
    print("\n".join(lines))
    print()

def emit_first128(kp1):
    """First-CMux forward half in ONE kernel: the body component's digit-extracting
    FFT (mask is conceptually zero) + merged conj-pair untangle + the 1x(k+1) MAC,
    spectra never leaving registers - the specs buffer round-trip of the old
    fwd_ext_a128 -> mac_body7_128 pair disappears."""
    _ctr[0] = 0
    lines.clear()
    emit(f"/// Fused first-CMux forward: body-only FFT + untangle + 1x{kp1} MAC (mask is zero).")
    emit(f"/// SAFETY: ext 512 f64 (body component); windows in [0,512); rows {kp1}*{kp1}*256 f64;")
    emit(f"/// accs {kp1}*256 f64; +simd128.")
    emit("#[inline(always)]")
    emit(f"#[allow(clippy::too_many_arguments)]")
    emit(f"pub unsafe fn first128(ext: *const f64, p1_e: usize, p1_o: usize, p2_e: usize, p2_o: usize, rows: *const f64, accs: *mut f64) {{")
    emit(f"    let s2v = f64x2_splat({fl(S2)});")
    emit(f"    let basev = f64x2_splat({fl(2 ** PBS_BASELOG)}); // B = 2^pbs_baselog")
    comp = kp1 - 1
    emit(f"    // ---- body component: pack+digits+h1, h4, h16, cross ----")
    emit(f"    let mut nre_buf = [0.0f64; 128];")
    emit(f"    let mut nim_buf = [0.0f64; 128];")
    emit(f"    {{")
    emit(f"    let rot_e = ext.add(p1_e);")
    emit(f"    let rot_o = ext.add(p1_o);")
    emit(f"    let c_e = ext.add(p2_e);")
    emit(f"    let c_o = ext.add(p2_o);")
    emit(f"    let nre = nre_buf.as_mut_ptr();")
    emit(f"    let nim = nim_buf.as_mut_ptr();")
    xs = []
    for t in range(HALF):
        tw = [complex(math.cos(-math.pi * (2 * t + u) / M), math.sin(-math.pi * (2 * t + u) / M)) for u in (0, 1)]
        digs = []
        for arr_r, arr_c in (("rot_e", "c_e"), ("rot_o", "c_o")):
            rv = load(arr_r, 2 * t)
            cv = load(arr_c, 2 * t)
            t0 = v(); emit(f"    let {t0} = f64x2_sub({rv}, {cv});")
            y = v(); emit(f"    let {y} = f64x2_sub({t0}, f64x2_nearest({t0}));")
            d = v(); emit(f"    let {d} = f64x2_nearest(f64x2_mul({y}, basev));")
            digs.append(d)
        xs.append(cmul_const(digs[0], digs[1], tw[0], tw[1]))
    X = sr_fft(xs, forward=True)
    emit_cross_ssa(X, forward=True)
    emit(f"    }}")
    emit(f"    // ---- merged untangle + 1x{kp1} MAC ----")
    for k in range(0, HALF, 2):
        kb = M - 2 - k
        om = [complex(math.cos(-math.pi * (2 * (k + u) + 1) / N), math.sin(-math.pi * (2 * (k + u) + 1) / N)) for u in (0, 1)]
        omp = [w * complex(0.0, -1.0) for w in om]
        ckr = v(); emit(f"    let {ckr} = v128_load(nre_buf.as_ptr().add({k}) as *const v128);")
        cki = v(); emit(f"    let {cki} = v128_load(nim_buf.as_ptr().add({k}) as *const v128);")
        rr = v(); emit(f"    let {rr} = v128_load(nre_buf.as_ptr().add({kb}) as *const v128);")
        ri = v(); emit(f"    let {ri} = v128_load(nim_buf.as_ptr().add({kb}) as *const v128);")
        cmr = revlanes(rr)
        cmi = revlanes(ri)
        ur = add(ckr, cmr)
        ui = sub(cki, cmi)
        wr = sub(ckr, cmr)
        wi = add(cki, cmi)
        pr, pi = cmul_const(wr, wi, omp[0], omp[1])
        specA = (add(ur, pr), add(ui, pi))
        sbr_ = sub(ur, pr)
        sbi_ = sub(ui, pi)
        specB = (revlanes(sbr_), revlanes(sbi_))
        for grp, spec, negi in ((k, specA, False), (kb, specB, True)):
            xr, xi = spec
            for oc in range(kp1):
                ro = (oc * kp1 + comp) * 256 + grp
                yr = v(); emit(f"    let {yr} = v128_load(rows.add({ro}) as *const v128);")
                yi = v(); emit(f"    let {yi} = v128_load(rows.add({ro + 128}) as *const v128);")
                op_re = "f64x2_add" if negi else "f64x2_sub"
                op_im = "f64x2_sub" if negi else "f64x2_add"
                prr = v(); emit(f"    let {prr} = {op_re}(f64x2_mul({xr}, {yr}), f64x2_mul({xi}, {yi}));")
                pii = v(); emit(f"    let {pii} = {op_im}(f64x2_mul({xr}, {yi}), f64x2_mul({xi}, {yr}));")
                emit(f"    v128_store(accs.add({oc * 256 + grp}) as *mut v128, {prr});")
                emit(f"    v128_store(accs.add({oc * 256 + 128 + grp}) as *mut v128, {pii});")
    emit("}")
    print("\n".join(lines))
    print()

def emit_inv7_last_ext(kp1):
    """Final-CMux inverse fused with sample-extract, all mod 2^16: for each mask
    component the untwist output pairs (new lower-copy values old − delta) convert
    directly to u16 at the extract's literal output offsets — the 6×256 f64 ext
    stores, their reloads, and the reversal shuffles all disappear. The body is the
    coeff-0 reduction feeding the b read-out. a_out: 1537 u16 ([a(kN) | b])."""
    _ctr[0] = 0
    lines.clear()
    emit(f"/// Fused final-CMux inverse + sample-extract (mod 2^16): mask untwist values")
    emit(f"/// convert to u16 at literal extract offsets; body = coeff-0 → b read-out.")
    emit(f"/// SAFETY: accs {kp1}×256 f64; exts read-only 512 f64 each; a_out {6 * 256 + 1} u16; +simd128.")
    emit("#[inline(always)]")
    emit(f"pub unsafe fn inv7_last_ext128(accs: *const f64, ext: *const f64, a_out: *mut u16) {{")
    emit(f"    let s2v = f64x2_splat({fl(S2)});")
    emit("    let two16 = f64x2_splat(65536.0f64);")
    for comp in range(kp1 - 1):
        emit(f"    // ---- mask component {comp}: pipeline → torus_u16 at extract offsets ----")
        emit(f"    {{")
        emit(f"    let spec = accs.add({comp * 256});")
        emit(f"    let out = ext.add({512 * comp});")
        emit("    let mut nre_buf = [0.0f64; 128];")
        emit("    let mut nim_buf = [0.0f64; 128];")
        emit("    let nre = nre_buf.as_mut_ptr();")
        emit("    let nim = nim_buf.as_mut_ptr();")
        xs = [None] * HALF
        for k in range(0, HALF, 2):
            kb = M - 2 - k
            om = [complex(math.cos(-math.pi * (2 * (k + u) + 1) / N), math.sin(-math.pi * (2 * (k + u) + 1) / N)) for u in (0, 1)]
            oip = [complex(0.0, 1.0) / w for w in om]
            skr, ski = load("spec", k), load("spec", M + k)
            rr, ri = load("spec", kb), load("spec", M + kb)
            smr = revlanes(rr)
            smi = revlanes(ri)
            ur = add(skr, smr)
            ui = sub(ski, smi)
            wr = sub(skr, smr)
            wi = add(ski, smi)
            pr, pi = cmul_const(wr, wi, oip[0], oip[1])
            xs[k // 2] = (add(ur, pr), add(ui, pi))
            br_ = sub(ur, pr)
            bi_ = sub(ui, pi)
            obr = revlanes(br_)
            obi = neg(revlanes(bi_))
            xs[kb // 2] = (obr, obi)
        X = sr_fft(xs, forward=False)
        emit_cross_ssa(X, forward=False)
        for j in range(0, M, 2):
            tw = [complex(math.cos(-math.pi * (j + t) / M), math.sin(-math.pi * (j + t) / M)) for t in (0, 1)]
            un = [w.conjugate() / (4 * M) for w in tw]
            rv, iv = load("nre", j), load("nim", j)
            cr, ci = cmul_const(rv, iv, un[0], un[1])
            # new lower values: E-lo[j..j+2] = old − cr ; O-lo[j..j+2] = old − ci.
            # extract mapping (a index base = comp·256):
            #   E-lo[0] → a[base] NEGATED; E-lo[u≥1] → a[base + 2·(128−u)]
            #   O-lo[u] (ext 256+u) → a[base + 2·(127−u) + 1]
            for (reg_off, val, parity) in ((0, cr, "E"), (256, ci, "O")):
                o0 = load("out", reg_off + j)
                nv = sub(o0, val)
                t = v(); emit(f"    let {t} = f64x2_sub({nv}, f64x2_nearest({nv}));")
                q = v(); emit(f"    let {q} = f64x2_nearest(f64x2_mul({t}, two16));")
                for lane in (0, 1):
                    u_ = j + lane
                    if parity == "E":
                        if u_ == 0:
                            # a[base] = torus(−e[0]): negate the lane value
                            emit(f"    *a_out.add({comp * 256}) = (-(f64x2_extract_lane::<{lane}>({q})) ) as i64 as u16;")
                            continue
                        idx = comp * 256 + 2 * (128 - u_)
                    else:
                        idx = comp * 256 + 2 * (127 - u_) + 1
                    emit(f"    *a_out.add({idx}) = f64x2_extract_lane::<{lane}>({q}) as i64 as u16;")
        emit(f"    }}")
    # body: coeff-0 reduction → b at a_out[kN]
    comp = kp1 - 1
    emit(f"    // ---- body: coeff-0 reduction → b read-out ----")
    emit(f"    {{")
    emit(f"    let spec = accs.add({comp * 256});")
    emit(f"    let out = ext.add({512 * comp});")
    acc = load("spec", 0)
    for o in range(2, 128, 2):
        x = load("spec", o)
        acc = add(acc, x)
    emit(f"    let c0 = (f64x2_extract_lane::<0>({acc}) + f64x2_extract_lane::<1>({acc})) * 0.00390625f64;")
    emit(f"    let e0 = *out - c0; // new E-lo[0] of the body (never stored back)")
    emit(f"    let nb = -e0;")
    emit(f"    let qb = nb - nb.round_ties_even();")
    emit(f"    *a_out.add({(kp1 - 1) * 256}) = (qb * 65536.0f64).round_ties_even() as i64 as u16;")
    emit(f"    }}")
    emit("}")
    print("\n".join(lines))
    print()

def emit_inv7(kp1, mode="std"):
    """All seven inverse pipelines in one kernel: one call per CMux instead of seven —
    call overhead, shadow-stack setup and constant materialization paid once.
    mode 'first': mask components overwrite (set), body accumulates.
    mode 'last': upper copy only (the −acc mirror is dead after the final rotation)."""
    _ctr[0] = 0
    lines.clear()
    name = {"std": "inv7_add128", "first": "inv7_first128", "last": "inv7_last128"}[mode]
    emit(f"/// Fused {kp1}× inverse ({mode}): omega-manip → split-radix → cross → untwist into")
    emit(f"/// the [E|O] extension accumulators, one call per CMux.")
    emit(f"/// SAFETY: accs {kp1}×256 f64; each ext 512 f64; +simd128.")
    emit("#[inline(always)]")
    emit(f"pub unsafe fn {name}(accs: *const f64, ext: *mut f64) {{")
    emit("    let half_c = f64x2_splat(0.5f64);")
    emit(f"    let s2v = f64x2_splat({fl(S2)});")
    emit("    let _ = s2v;")
    for comp in range(kp1):
        if mode == "last" and comp == kp1 - 1:
            # Body component: after the final CMux, sample-extract reads only ext[0]
            # (the b read-out). Coefficient 0 of the delta is (1/M)·Σ re-bins of the
            # MAC spectrum — one 64-load reduction replaces the whole pipeline.
            emit(f"    // ---- component {comp}: coeff-0 only (b read-out) ----")
            emit(f"    {{")
            emit(f"    let spec = accs.add({comp * 256});")
            emit(f"    let out = ext.add({512 * comp});")
            acc = load("spec", 0)
            for o in range(2, 128, 2):
                x = load("spec", o)
                acc = add(acc, x)
            emit(f"    let c0 = (f64x2_extract_lane::<0>({acc}) + f64x2_extract_lane::<1>({acc})) * 0.00390625f64;")
            emit(f"    *out = *out - c0; // E-lo[0] -= delta_0 (lower copy accumulate)")
            emit(f"    }}")
            continue
        emit(f"    // ---- component {comp} ----")
        emit(f"    {{")
        emit(f"    let spec = accs.add({comp * 256});")
        emit(f"    let out = ext.add({512 * comp});")
        emit("    let mut nre_buf = [0.0f64; 128];")
        emit("    let mut nim_buf = [0.0f64; 128];")
        emit("    let nre = nre_buf.as_mut_ptr();")
        emit("    let nim = nim_buf.as_mut_ptr();")
        xs = [None] * HALF
        for k in range(0, HALF, 2):
            kb = M - 2 - k
            om = [complex(math.cos(-math.pi * (2 * (k + u) + 1) / N), math.sin(-math.pi * (2 * (k + u) + 1) / N)) for u in (0, 1)]
            oip = [complex(0.0, 1.0) / w for w in om]  # i/ω: ½ folded into the untwist
            skr, ski = load("spec", k), load("spec", M + k)
            rr, ri = load("spec", kb), load("spec", M + kb)
            smr = revlanes(rr)
            smi = revlanes(ri)
            ur = add(skr, smr)
            ui = sub(ski, smi)
            wr = sub(skr, smr)
            wi = add(ski, smi)
            pr, pi = cmul_const(wr, wi, oip[0], oip[1])
            xs[k // 2] = (add(ur, pr), add(ui, pi))
            br_ = sub(ur, pr)
            bi_ = sub(ui, pi)
            obr = revlanes(br_)
            obi = neg(revlanes(bi_))
            xs[kb // 2] = (obr, obi)
        X = sr_fft(xs, forward=False)
        emit_cross_ssa(X, forward=False)
        for j in range(0, M, 2):
            tw = [complex(math.cos(-math.pi * (j + t) / M), math.sin(-math.pi * (j + t) / M)) for t in (0, 1)]
            un = [w.conjugate() / (4 * M) for w in tw]  # absorbs the 2×·2× pipeline scale
            rv, iv = load("nre", j), load("nim", j)
            cr, ci = cmul_const(rv, iv, un[0], un[1])
            if mode == "first" and comp < kp1 - 1:
                # mask component: known-zero — overwrite both copies, no loads
                store("out", 128 + j, cr)
                store("out", 256 + 128 + j, ci)
                store("out", j, neg(cr))
                store("out", 256 + j, neg(ci))
            elif mode == "last":
                # only the −acc mirror is read after the final rotation (sample-extract
                # consumes the lower copy negation-free)
                n0 = load("out", j)
                store("out", j, sub(n0, cr))
                n1 = load("out", 256 + j)
                store("out", 256 + j, sub(n1, ci))
            else:
                o0 = load("out", 128 + j)
                store("out", 128 + j, add(o0, cr))
                o1 = load("out", 256 + 128 + j)
                store("out", 256 + 128 + j, add(o1, ci))
                n0 = load("out", j)
                store("out", j, sub(n0, cr))
                n1 = load("out", 256 + j)
                store("out", 256 + j, sub(n1, ci))
        emit(f"    }}")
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
emit_fwd_ext(False)
emit_first128(7)
emit_fwd7_mac(7)
emit_mac_first(7)
emit_inv()
emit_inv(upper_only=True)
emit_inv(overwrite=True)
emit_inv7(7)
emit_inv7(7, mode="first")
emit_inv7_last_ext(7)
emit_ks_all16(572, 6, 16, 96)
emit_ks_widen(576)
