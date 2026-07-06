# Results log

Leaderboard of recorded submissions. Full narratives live in
[`history/entries/`](history/entries/).

Every submission must be **≥128-bit secure** (standard lattice-estimator model — primal-uSVP
with BDGL16 sieving gate-count — checked by the built-in estimator). **SCORE is
deterministic wasm gas**: the wasmtime fuel (≈ executed instructions, `+simd128`, pinned
toolchain) consumed by one programmable bootstrap (lower is better). Gas is bit-for-bit
reproducible on every machine — local and CI agree exactly.

> **Scoring changed after entry 0008** from wall-clock nanoseconds to **deterministic gas**.
> Wall-clock had wedged the ledger: the record was set on hardware the CI runner could not
> match, so valid improvements failed the "must beat record" integrity check with scores
> that were 2–3× off for machine reasons alone. Boolean-era entries (0003–0007) were
> **re-scored** with a replica gas harness at their recorded commits (identical metering;
> ~0.3% crate-boundary codegen skew vs the in-crate harness). Entry 0008 carries the
> official in-crate number. Historical wall-clock figures remain in each entry's narrative.

> **Challenge spec changed at entry 0003** to a **boolean gate bootstrap**
> (`REQUIRED_MESSAGE_BITS = 2`, the rs-tfhe / CGGI setting). Entries 0000–0002 used the earlier
> **4-message** spec (`message_bits = 3`, a tighter noise budget); they predate gas scoring and
> are listed without a SCORE (historical wall-clock in the note).

**Current record: 107364441** (@10d9e, entry 0063)

| # | date | author | SCORE | spec | commit | entry | note |
|---|------|--------|-------|------|--------|-------|------|
| 0000 | 2026-06-28 | @10d9e | — | 4-msg | `secure` | [0000](history/entries/0000-baseline.md) | 128-bit f64-FFT CGGI baseline at N=2048 (49.5ms wall, pre-gas) |
| 0001 | 2026-06-28 | @10d9e | — | 4-msg | `rstfhe` | [0001](history/entries/0001--10d9e.md) | rs-tfhe-style N=1024 params (n=768), 132/129.6-bit (32.4ms wall, pre-gas) |
| 0002 | 2026-06-29 | @10d9e | — | 4-msg | `fastpbs` | [0002](history/entries/0002--10d9e.md) | hand radix-4 SIMD FFT, split spectra, branchless decompose (18.4ms wall, pre-gas) |
| 0003 | 2026-06-29 | @10d9e | 1763550042 | **boolean** | `adc0b35` | [0003](history/entries/0003--10d9e.md) | **boolean gate** at n=700 — beats rs-tfhe (14.9ms wall then; gas re-based) |
| 0004 | 2026-06-29 | @10d9e | 1210914820 | **boolean** | `608d757` | [0004](history/entries/0004--10d9e.md) | **module-LWE (k=4,N=256) split** — FFT work ∝(k+1)/(2k) (11.6ms wall then; gas re-based) |
| 0005 | 2026-06-29 | @10d9e | 1176291817 | **boolean** | `47d0752` | [0005](history/entries/0005--10d9e.md) | n→680 (LWE security floor); k=4/N=256/ℓ=3 pinned as ℓ=3-era optimum (gas re-based) |
| 0006 | 2026-07-03 | @10d9e | 885387922 | **boolean** | `3da4ad0` | [0006](history/entries/0006--10d9e.md) | **ℓ=1 gadget via deep-σ GLWE** (k=6, N=256, D=1536) — 25% fewer transforms/MACs (gas re-based) |
| 0007 | 2026-07-03 | @10d9e | 840327182 | **boolean** | `89016e6` | [0007](history/entries/0007--10d9e.md) | fused CMux glue: in-place rotate−diff−decompose + accumulate-on-inverse (gas re-based) |
| 0008 | 2026-07-03 | @10d9e | 777889231 | **boolean** | `08a0c82` | [0008](history/entries/0008--10d9e.md) | twiddle-free h=1 radix-4 stage kernel (stride-4 SIMD; official gas harness) |
| 0009 | 2026-07-03 | @10d9e | 438987321 | -338901910 (new record) | `1476bb2` | [0009](history/entries/0009--10d9e.md) | Port the SIMD kernels to core::arch::wasm32 simd128 (−43.6% gas) The scored bu… |
| 0010 | 2026-07-03 | @10d9e | 403363373 | -35623948 (new record) | `b39eb0a` | [0010](history/entries/0010--10d9e.md) | Fused multi-row MAC: one spectrum pass for all k+1 rows (−8.1% gas) The extern… |
| 0011 | 2026-07-03 | @10d9e | 393300350 | -10063023 (new record) | `82bca78` | [0011](history/entries/0011--10d9e.md) | Fused multi-row MAC: one spectrum pass for all k+1 rows (−8.1% gas) The extern… |
| 0012 | 2026-07-03 | @10d9e | 392927782 | -372568 (new record) | `92a33c4` | [0012](history/entries/0012--10d9e.md) | Two-lane u64 kernel for the rotated-diff gadget digit extraction (NEG as const g… |
| 0013 | 2026-07-03 | @10d9e | 372603561 | -20324221 (new record) | `1f63199` | [0013](history/entries/0013--10d9e.md) | Spend the deterministic margin: fine ks gadget (B=4, ℓ=10) buys n 680→600 (−5.2%… |
| 0014 | 2026-07-03 | @10d9e | 293976253 | -78627308 (new record) | `7e94aa6` | [0014](history/entries/0014--10d9e.md) | Generated fully-unrolled M=128 FFT kernels (−21.1% gas) Under uniform fuel, lo… |
| 0015 | 2026-07-03 | @10d9e | 271819810 | -22156443 (new record) | `ab8b820` | [0015](history/entries/0015--10d9e.md) | Flat GGSW layout + generated mac7 kernels; zeroing pass eliminated (−7.5% gas)… |
| 0016 | 2026-07-03 | @10d9e | 236965986 | -34853824 (new record) | `782fb5e` | [0016](history/entries/0016--10d9e.md) | Flat key-switch key + generated ks row MAC (−12.8% gas) Doubling experiments e… |
| 0017 | 2026-07-03 | @10d9e | 205921014 | -31044972 (new record) | `b36fcd5` | [0017](history/entries/0017--10d9e.md) | SSA-promote the generated FFT: function-local scratch unlocks LLVM store forward… |
| 0018 | 2026-07-03 | @10d9e | 203631636 | -2289378 (new record) | `5a6f0a6` | [0018](history/entries/0018--10d9e.md) | Fuse the forward FFT into the row MAC (−1.1% gas) fwd_mac7_{first,add}128: the… |
| 0019 | 2026-07-03 | @10d9e | 196357261 | -7274375 (new record) | `241a80d` | [0019](history/entries/0019--10d9e.md) | Fused key-switch column MAC: all 10 levels in one accumulator pass (−3.6% gas)… |
| 0020 | 2026-07-03 | @10d9e | 189121165 | -7236096 (new record) | `88ce801` | [0020](history/entries/0020--10d9e.md) | Key-switch gadget ℓ 10→7: fewer levels = less noise past the residual floor (−3.… |
| 0021 | 2026-07-03 | @10d9e | 186700429 | -2420736 (new record) | `d42b39a` | [0021](history/entries/0021--10d9e.md) | Key-switch ℓ 6: the noise-minimal gadget corner (−1.3% gas) One level further do… |
| 0022 | 2026-07-04 | @10d9e | 184223960 | -2476469 (new record) | `a391efa` | [0022](history/entries/0022--10d9e.md) | n 600→592: spend the reclaimed ks noise on a smaller LWE dimension (−1.3% gas) T… |
| 0023 | 2026-07-04 | @10d9e | 174398412 | -9825548 (new record) | `2a8ee2b` | [0023](history/entries/0023--10d9e.md) | f64-domain accumulator: delete the u64↔f64 boundary from the hot loop (−5.3% gas… |
| 0024 | 2026-07-04 | @10d9e | 166736688 | -7661724 (new record) | `3b5f897` | [0024](history/entries/0024--10d9e.md) | Vertical two-lane FFT: both half-size FFTs ride the SIMD lanes (−4.4% gas) Lay t… |
| 0025 | 2026-07-04 | @10d9e | 152872474 | -13864214 (new record) | `9fc1f94` | [0025](history/entries/0025--10d9e.md) | Mega-MAC: one spectral pass per CMux, accumulators in registers (−8.3% gas) Un-f… |
| 0026 | 2026-07-04 | @10d9e | 150809012 | -2063462 (new record) | `79be4ef` | [0026](history/entries/0026--10d9e.md) | n 584: spend the measured margin surplus on 8 fewer CMux (−1.35% gas) In-VM marg… |
| 0027 | 2026-07-04 | @10d9e | 142242993 | -8566019 (new record) | `9c97c76` | [0027](history/entries/0027--10d9e.md) | Conjugate-pair untangle and omega-manip: each spectral pair computed once (−5.7%… |
| 0028 | 2026-07-04 | @10d9e | 142230750 | -12243 (new record) | `9835c4f` | [0028](history/entries/0028--10d9e.md) | SSA-fuse pack→stage-1 and omega→stage-1 (−12k gas) Each stage-1 butterfly now co… |
| 0029 | 2026-07-04 | @10d9e | 140295276 | -1935474 (new record) | `ca1d846` | [0029](history/entries/0029--10d9e.md) | n 576: another 8 CMux off the blind rotation (−1.36% gas) σ_lwe 2^50.25→2^50.45 … |
| 0030 | 2026-07-04 | @10d9e | 139765254 | -530022 (new record) | `2cbe1f3` | [0030](history/entries/0030--10d9e.md) | Key-switch column tune-up: b folded into rows, branchless digits (−0.4% gas) Two… |
| 0031 | 2026-07-04 | @10d9e | 139723308 | -41946 (new record) | `aed7f03` | [0031](history/entries/0031--10d9e.md) | First-CMux light path: the mask is still zero (−42k gas) On the first non-trivia… |
| 0032 | 2026-07-04 | @10d9e | 132727729 | -6995579 (new record) | `3e8969a` | [0032](history/entries/0032--10d9e.md) | Negacyclic-extension accumulator: digit extraction fused into the forward FFT (−… |
| 0033 | 2026-07-04 | @10d9e | 131651235 | -1076494 (new record) | `f1aec54` | [0033](history/entries/0033--10d9e.md) | Fused test-poly build + bounds-elided rotation loop (−44k gas) Build the rotated… |
| 0034 | 2026-07-04 | @10d9e | 130298793 | -1352442 (new record) | `984590b` | [0034](history/entries/0034--10d9e.md) | Key-switch 4-coordinate batching: ab traffic amortized 4× (−1.0% gas) One kernel… |
| 0035 | 2026-07-04 | @10d9e | 127278507 | -3020286 (new record) | `f82c38f` | [0035](history/entries/0035--10d9e.md) | Whole forward half in one kernel: spectra never leave registers (−2.3% gas) fwd7… |
| 0036 | 2026-07-04 | @10d9e | 127272805 | -5702 (new record) | `61c2ff1` | [0036](history/entries/0036--10d9e.md) | First/last-CMux inverse variants (−5.7k gas) inv_set128: on the first CMux the m… |
| 0037 | 2026-07-04 | @10d9e | 127047397 | -225408 (new record) | `62b7b71` | [0037](history/entries/0037--10d9e.md) | Key-switch 8-coordinate batching (−0.18% gas) Same amortization as #31, doubled:… |
| 0038 | 2026-07-04 | @10d9e | 124522365 | -2525032 (new record) | `49a9e3c` | [0038](history/entries/0038--10d9e.md) | Split-radix SSA FFT: recursion as symbol shuffling (−2.0% gas) Replace the three… |
| 0039 | 2026-07-04 | @10d9e | 123490969 | -1031396 (new record) | `1c913fa` | [0039](history/entries/0039--10d9e.md) | Fold the untangle/omega halving into the untwist constant (−0.8% gas) The genera… |
| 0040 | 2026-07-04 | @10d9e | 120482026 | -3008943 (new record) | `f9b86ab` | [0040](history/entries/0040--10d9e.md) | Even/odd split accumulator layout + scratch micro-shaves (−2.4% gas) Store each … |
| 0041 | 2026-07-04 | @10d9e | 120301658 | -180368 (new record) | `d7f5972` | [0041](history/entries/0041--10d9e.md) | SIMD digit extraction and sample-extract on the split layout (−67k gas) Key-swit… |
| 0042 | 2026-07-04 | @10d9e | 119148214 | -1153444 (new record) | `6730d81` | [0042](history/entries/0042--10d9e.md) | SIMD digit/read-out lanes + 16-coordinate key-switch batching (−0.15% gas) Three… |
| 0043 | 2026-07-04 | @10d9e | 119145067 | -3147 (new record) | `a5da4df` | [0043](history/entries/0043--10d9e.md) | Fused first/last-CMux inverse variants (−3.1k gas) The boundary CMuxes get the s… |
| 0044 | 2026-07-04 | @10d9e | 119116628 | -28439 (new record) | `0598339` | [0044](history/entries/0044--10d9e.md) | inline(always) on the per-CMux kernels (−28k gas) The two hot generated kernels … |
| 0045 | 2026-07-04 | @10d9e | 118661084 | -455544 (new record) | `51bd7a2` | [0045](history/entries/0045--10d9e.md) | Mixed-radix ks gadget (5×base-4 + base-2 tail) buys n=574 (−0.35% gas) Row noise… |
| 0046 | 2026-07-04 | @10d9e | 111993427 | -6667657 (new record) | `a37d7c6` | [0046](history/entries/0046--10d9e.md) | The key-switch was 13.4M of the 118.7M gas (11.3%): 96 blocks × 96 u64 rows × 28… |
| 0047 | 2026-07-04 | @10d9e | 111579148 | -414279 (new record) | `7f63ab5` | [0047](history/entries/0047--10d9e.md) | Two coupled retunes that convert noise-budget slack into fewer CMuxes. (1) pbs_b… |
| 0048 | 2026-07-04 | @10d9e | 108266273 | -3312875 (new record) | `fa3dda0` | [0048](history/entries/0048--10d9e.md) | Second halving of the key-switch modulus, 2^32 → 2^16: every MAC rides eight u16… |
| 0049 | 2026-07-04 | @10d9e | 108246436 | -19837 (new record) | `a7a9549` | [0049](history/entries/0049--10d9e.md) | Three small independent shaves. (1) After the final CMux, sample-extract reads e… |
| 0050 | 2026-07-04 | @10d9e | 108156890 | -89546 (new record) | `66a3549` | [0050](history/entries/0050--10d9e.md) | After the last CMux, the inverse pipeline wrote 6×256 f64 lower-copy values into… |
| 0051 | 2026-07-04 | @10d9e | 108154200 | -2690 (new record) | `9060665` | [0051](history/entries/0051--10d9e.md) | The key-switch output was scaled back to q = 2^64 by a Rust iterator (map + coll… |
| 0052 | 2026-07-04 | @10d9e | 108026520 | -127680 (new record) | `b366262` | [0052](history/entries/0052--10d9e.md) | The merged untangle in fwd7_mac128 produces each conjugate-mirror spectrum group… |
| 0053 | 2026-07-05 | @10d9e | 108026397 | -123 (new record) | `2b31620` | [0053](history/entries/0053--10d9e.md) | The forward kernels took the gadget base as a runtime argument (±B, the sign car… |
| 0054 | 2026-07-05 | @10d9e | 108026359 | -38 (new record) | `2c9a080` | [0054](history/entries/0054--10d9e.md) | Gas side (the SCORE): the ks output widen kernel now covers the full padded widt… |
| 0055 | 2026-07-05 | @10d9e | 107976594 | -49765 (new record) | `1ea6512` | [0055](history/entries/0055--10d9e.md) | Gas (the SCORE, −49,765): (1) the per-CMux rotation-window arithmetic (parity sp… |
| 0056 | 2026-07-05 | @10d9e | 107972593 | -4001 (new record) | `34b3a84` | [0056](history/entries/0056--10d9e.md) | Gas (the SCORE, -4,001): (1) the ks output widen now places each u16 into the to… |
| 0057 | 2026-07-05 | @10d9e | 107908897 | -63696 (new record) | `8098333` | [0057](history/entries/0057--10d9e.md) | The seven GLWE accumulator extension buffers (one 512-f64 [E|O] extension per co… |
| 0058 | 2026-07-05 | @10d9e | 107904177 | -4720 (new record) | `253f4f7` | [0058](history/entries/0058--10d9e.md) | Gas (the SCORE, -4,720): the bootstrap key was a Vec of 572 per-CMux GgswFourier… |
| 0059 | 2026-07-05 | @10d9e | 107872034 | -32143 (new record) | `8e7ecc0` | [0059](history/entries/0059--10d9e.md) | cmux_assign re-derived its world on EVERY CMux: the generated-shape guard (kp1 =… |
| 0060 | 2026-07-05 | @10d9e | 107688694 | -183340 (new record) | `e045acf` | [0060](history/entries/0060--10d9e.md) | Two coupled parameter moves that convert noise-budget slack into one fewer exter… |
| 0061 | 2026-07-05 | @10d9e | 107390445 | -298249 (new record) | `c17b42a` | [0061](history/entries/0061--10d9e.md) | Three couplings on the specialized rotation loop. (1) The first-CMux forward pai… |
| 0062 | 2026-07-05 | @10d9e | 107364468 | -25977 (new record) | `c88df60` | [0062](history/entries/0062--10d9e.md) | The whole-key-switch kernel processed its 96 coordinate-blocks one at a time: ev… |
| 0063 | 2026-07-06 | @10d9e | 107364441 | -27 (new record) | `0e6de32` | [0063](history/entries/0063--10d9e.md) | Two micro-eliminations in the key-switch tail. (1) The b accumulator's horizonta… |
