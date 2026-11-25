# NOTES_FP32REF — FP16 default vs TF32: which is closer to the FP32 truth (mixed equilibrated CH4/O2 data)

fp32ref agent, 2026-11-25 15:39-16:45 UTC (job 238001), worktree `integ`, GPU 0, measurement only (no library file
edited, no commits). All Dynamis runs W=1, accuracy only (timings in these logs mean nothing: up to 3 runs shared GPU 0).

## TL;DR
* Neither is "right". Every TF32-mode path is biased LOW in energy, extensively (constant per atom from 2k to 16k):
  stock TF32 **-2.1e-4 eV/atom** (-3.34 eV at 16k), fused FP16_PARTS=off -2.0e-4 (-3.26 eV), fused default (FP16 +
  exact Wigner) **-1.33e-4 eV/atom** (-2.13 eV). => the default is CLOSER to the truth in energy; the +1.1-1.2 eV
  (16k) / +5 eV (64k) gap seen in NOTES_4GPU is the default removing part of a TF32 bias, not adding an error.
* Forces: all TF32-mode paths 1.37-1.53e-3 rel (stock 1.44e-3, default 1.47e-3, off 1.51e-3 at 16k). On this mixed data the
  default is NOT more accurate in forces than stock (on splited data it was 1.22 vs 1.39e-3). The best measured path is
  exact Wigner WITHOUT the FP16 GEMM groups: **1.29e-3** (16k).
* Energy-offset decomposition at 16k (eV; sums to the measured totals): TF32 energy head **-1.09**, TF32 in the 4 FP16-able
  GEMM groups -1.22, TF32 l=2 Wigner einsum **-0.76**, other TF32 (EDE fc3, embeddings, ...) -0.29, fused FP16 edge block
  +0.10 (unbiased), FP16 GEMM groups themselves (when they replace TF32) **-0.85**.
* Recommendation: keep the exact Wigner; take the energy head out of TF32 (free, -6.8e-5 eV/atom of bias, no force change);
  FP16 groups are accuracy-negative for forces -> per-component: keep `ede,node` (or none), drop `rad1,rad2`
  (details + table below).

## Setup
* Reference: fairchem uma-s-1p2 eager, TF32 off everywhere (`allow_tf32=False`, `set_float32_matmul_precision("highest")`,
  InferenceSettings tf32=False), external graph = `profile_uma_breakdown.load_data` (radius_graph_pbc_cuda, cutoff 6,
  **+cell_offsets**). Script `benchmarks/uma_fused/make_ref_mixed.py <system> <out.npz> fp32|fp64|fp32gen`.
  FP64 = fairchem GENERAL backend (the fast-GPU backend has fp32-only Triton Wigner kernels) with
  InferenceSettings `base_precision_dtype=torch.float64` (data cast to fp64 before the lazy MOLE merge).
  Files: `/mnt/home/hqin1/data/uma_fused/fp32ref_mixed/ch4_{2k,4k,8k,16k}_mixed_fp32.npz`, `ch4_{2k,4k,8k}_mixed_fp64.npz`,
  `ch4_2k_mixed_fp32.pt` (e2e_forces FP32REF format). 16k FP64 OOMs (general backend, 184 GB) -> not available.
* Reference quality: FP32 vs FP64: 2k dE -0.0005 eV, forces 2.0e-5 rel; 4k +0.0007 eV, 1.7e-5; 8k +0.019 eV, 3.9e-5.
  fast-GPU vs general backend in FP32 (2k): 1.6e-4 eV. FP32 run-to-run: forces 1-2e-6, E <= 4e-3 eV.
  **Dynamis stock with TF32 off** (`dist_bench_fp32.py`) vs the reference: 2k +0.001 eV / 2.2e-5, 8k -0.017 eV / 3.8e-5
  -> Dynamis graph, data order, ghosts, units all exact; every difference below is precision.
* Dynamis runs: `benchmarks/uma_fused/dist_bench.py` W=1 (torchrun nproc 1) `--dump`, atom order = file order.
  stock = UMAModel turbo (TF32 compiled); fused = `--fused --graph --exchanger default` (+ FP16_PARTS variants).
  New wrappers (benchmarks only): `dist_bench_fp32.py` (copy, TF32 off), `dist_bench_fp32iso.py` (also keeps the fused path
  TF32-off: `dynamis_fused.fused_inference_settings` FORCES tf32=True, so `dist_bench_fp32.py --fused` is still TF32 mode:
  its e32off/e32dflt runs equal off/dflt and are NOT isolations), `dist_bench_head64.py` (TF32 mode, energy_block in FP64
  via `torch.func.functional_call` with fp64 params; works under compile + whole-call graph).
  Compare: `python benchmarks/uma_fused/cmp_ref_mixed.py /mnt/home/hqin1/data/uma_fused/fp32ref_mixed logs/fp32ref [tags]`
  (full table: `logs/fp32ref/cmp_all.txt`). Logs/dumps/commands: `logs/fp32ref/` (runs.log, run1.sh, batch1-8.sh, xchk*.sh).
  Tags: stock, off (FP16_PARTS=off), dflt (unset = all,wig32), noRad1/noRad2/noEde/noNode (drop one group), noWig
  (FP16_PARTS=all), wigOnly (wig32), iso* (TF32 off around the fused path), h64* (energy head FP64), stock32 (TF32 off).

## Results vs the FP32 reference (W=1; dE = E - E_ref; F rel = ||dF||/||F_ref||; F max = max |dF| eV/A)
| config | 2k dE eV | 4k | 8k | 16k dE eV | 16k dE/atom | 2k F rel | 16k F rel | 16k F max |
|---|---|---|---|---|---|---|---|---|
| stock Dynamis TF32 | -0.397 | -0.922 | -1.865 | -3.344 | -2.09e-4 | 1.40e-3 | 1.44e-3 | 8.6e-3 |
| fused FP16_PARTS=off (TF32 + FP16 edge block) | -0.433 | -0.929 | -1.772 | -3.256 | -2.03e-4 | 1.53e-3 | 1.51e-3 | 1.1e-2 |
| **fused default** (FP16 groups + exact Wigner) | -0.271 | -0.628 | -1.272 | **-2.129** | **-1.33e-4** | 1.45e-3 | 1.47e-3 | 1.1e-2 |
| default minus rad1 (noRad1) | -0.297 | | | -2.282 | -1.43e-4 | 1.44e-3 | 1.41e-3 | 1.1e-2 |
| default minus rad2 (noRad2) | -0.300 | | | -2.260 | -1.41e-4 | 1.42e-3 | 1.42e-3 | 1.1e-2 |
| default minus ede (noEde) | -0.267 | | | -2.198 | -1.37e-4 | 1.45e-3 | 1.43e-3 | 1.2e-2 |
| default minus node (noNode) | -0.281 | | | -2.233 | -1.40e-4 | 1.47e-3 | 1.45e-3 | 1.1e-2 |
| default minus Wigner fix (FP16_PARTS=all) | -0.375 | -0.875 | -1.656 | -2.883 | -1.80e-4 | 1.64e-3 | **1.67e-3** | 1.1e-2 |
| exact Wigner only (FP16_PARTS=wig32) | -0.310 | -0.733 | -1.392 | -2.500 | -1.56e-4 | 1.38e-3 | **1.29e-3** | 9.2e-3 |
| default + energy head FP64 (h64dflt) | -0.147 | | | **-1.037** | -6.5e-5 | 1.47e-3 | 1.48e-3 | 1.1e-2 |
| off + energy head FP64 (h64off) | -0.279 | | | -2.170 | -1.36e-4 | 1.52e-3 | 1.50e-3 | 1.1e-2 |
| wig32 + head FP64 (h64wig) | -0.185 | | | -1.409 | -8.8e-5 | 1.38e-3 | **1.31e-3** | 9.6e-3 |
| ede,node,wig32 + head FP64 (h64sel) | -0.170 | | | -1.311 | -8.2e-5 | 1.38e-3 | 1.39e-3 | 1.1e-2 |
| ISO: fused edge block FP16 only, rest true FP32 (isooff) | +0.008 | | | +0.101 | +6e-6 | 8.7e-4 | **7.9e-4** | 6.6e-3 |
| ISO: default FP16 groups + exact Wigner, rest FP32 (isodflt) | -0.117 | | | -0.748 | -4.7e-5 | 1.43e-3 | 1.42e-3 | 1.3e-2 |
| stock TF32 OFF (stock32, sanity) | +0.001 | | -0.017 | | | 2.2e-5 | (8k 3.8e-5) | |
Cross-checks: e2e harness (fairchem backbone + fused patches, `--no-tf32`, FP16_PARTS=off, mixed 2k) |dE| 0.026 eV,
8.3e-4 (= isooff); harness TF32 mode |dE| 0.41 eV, 1.55e-3 (= off); e2e fairchem TF32 compiled |dE| 0.39 eV, 1.41e-3
(= stock). Round-4 4-GPU dumps (logs/4gpu) vs the 16k reference: stock W=1..4 -3.28..-3.35 eV / 1.43-1.45e-3, fused
default W=1..4 -2.08..-2.11 eV / 1.46-1.48e-3, f1tf32 -3.21 / 1.52e-3 -> partitioning changes nothing; run-to-run
of the vs-reference metric: +-0.03 eV, +-0.01e-3.
Per-atom offsets are flat in N (stock -1.99/-2.31/-2.33/-2.09e-4, default -1.36/-1.57/-1.59/-1.33e-4 eV/atom at 2/4/8/16k)
-> the energy error is SYSTEMATIC (extensive: 2k->16k x7.5-8 = N, a random error would grow x2.8 = sqrt(N)); NOTES_4GPU's
64k W=4 default-vs-stock gap 5.0 eV = 4x the 16k gap fits the same per-atom bias.

## Energy offset: which component (16k, eV)
| source | eV at 16k | per atom | how measured |
|---|---|---|---|
| fused FP16 edge block | +0.10 | +6e-6 | isooff (unbiased; 2k +0.008) |
| TF32 l=2 Wigner einsum | -0.76 | -4.7e-5 | off - wigOnly (2k -0.12) |
| TF32 energy head (energy_block MLP, per-atom energies) | **-1.09** | -6.8e-5 | dflt - h64dflt = off - h64off = -1.09 (2k -0.12/-0.15) |
| TF32 in rad1/rad2/ede/node GEMMs | -1.22 | -7.6e-5 | (dflt - wigOnly) - (isodflt - isooff) |
| FP16 in the same groups (their own bias) | -0.85 | -5.3e-5 | isodflt - isooff. Net TF32->FP16 shift per group (dflt - drop-one): rad1 +0.15, rad2 +0.13, node +0.10, ede +0.07 (all four together +0.37 = dflt - wigOnly) |
| remaining TF32 (EDE fc3, embeddings, other small GEMMs) | -0.29 | -1.8e-5 | h64dflt - isodflt |
Checks: off = 0.10 - 0.76 - 1.09 - 1.22 - 0.29 = -3.26 (measured -3.256); default = 0.10 - 0.85 - 1.09 - 0.29 = -2.13 (-2.129).
Interpretation: TF32 rounding shrinks operand magnitudes coherently (all TF32 paths bias the same sign); in the energy head
and in the l=2 Wigner (D entries feed every message) that bias sums coherently over atoms/edges. FP16 operands are
round-to-nearest but their FP16-stored activations (before LayerNorm/SiLU) still leave a smaller net bias. The fused edge
block (FP16 operands, fp32 accumulate, exact geometry) has no measurable bias and the smallest force error (7.9e-4).

## Forces (16k)
Error floor = fused edge block 7.9e-4 (isooff). TF32 non-edge parts with exact Wigner add ~1.0e-3 in quadrature (wigOnly
1.29e-3); the TF32 Wigner adds a lot (off 1.51e-3 / noWig 1.67e-3); the four FP16 groups add ~0.7e-3 in quadrature on top
of TF32-mode wig (1.29 -> 1.47e-3) and ~1.2e-3 in isolation (0.79 -> 1.42e-3); drop-one: rad1 and rad2 matter most
(1.47 -> 1.41 / 1.42), ede 1.43, node 1.45. The head affects energy only (1.47 vs 1.48e-3). F max ~1e-2 eV/A for all
TF32-mode fused paths (stock 8.6e-3, wigOnly 9.2e-3, isooff 6.6e-3).

## Recommendation (default)
1. Keep the exact Wigner (wig32): biggest single gain (16k forces 1.67 -> 1.47e-3 with FP16 groups, 1.51 -> 1.29e-3 without;
   energy +0.76 eV) at ~0 cost (NOTES_ROUND5).
2. NEW, do it: run the energy head (energy_block, [N,128] MLP) out of TF32 (fp32-ieee or fp64; tiny GEMMs, ~0 cost):
   removes -1.09 eV at 16k (-6.8e-5 eV/atom), half of the default's remaining offset; forces unchanged. Needs a library
   patch (e.g. a `head` part in fp16_patches.py doing what `benchmarks/uma_fused/dist_bench_head64.py` does) — not done here.
3. FP16 GEMM groups: they only look better in energy because the TF32 they replace is more biased; for forces they are a net
   loss (1.29-1.31e-3 -> 1.47-1.48e-3 at 16k). Per-component choice:
   * accuracy-first: `FP16_PARTS=wig32` + head fix -> 16k -1.41 eV (-8.8e-5 eV/atom, 2.4x smaller than stock), forces
     1.31e-3 (best; stock 1.44e-3); costs the ~1.6 ms FP16 gain at 16k W=1 (~3 %, NOTES_ROUND5 R12), ~0.1 ms at 2k.
   * compromise (recommended default): `FP16_PARTS=ede,node,wig32` + head fix -> -1.31 eV (-8.2e-5), forces 1.39e-3
     (2k 1.38e-3 = wig32-only); drops rad1+rad2 (the force-sensitive groups; estimated ~0.7-0.8 ms of the ~1.6 ms gain from NOTES_FP16 R3/R9).
   * keep all four only if the ~3 % matters more than ~0.15e-3 force error (then still add the head fix: -1.04 eV, 1.48e-3).
   Timings of these variants were NOT measured here (GPU shared); re-time with the canonical e2e harness before switching.

## Open
* 16k FP64 reference does not fit (general backend); FP32 ref is within 0.02 eV / 4e-5 of FP64 at <= 8k.
* The fused path ignores `InferenceSettings(tf32=False)` (fused_inference_settings forces TF32): intended (validated
  mode), but worth a comment/flag if a pure-FP32 fused mode is ever wanted.
* Head fix + chosen FP16 set: implement in fp16_patches/dynamis_fused, then NVE check and timing (2k/16k, W=1 and W=4).
