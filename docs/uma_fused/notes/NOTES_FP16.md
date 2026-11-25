# NOTES_FP16 — 16-bit (FP16/BF16) for the non-edge-block parts of uma-s-1p2 energy+forces (survey + prototype)

fp16 agent, 2026-11-25 01:50- UTC, worktree `/mnt/home/hqin1/git/Dynamis-wt/fp16` (copy of `integ` incl. cell-offset sign
fix + velocity-units fix), GPU 0 (timing) + GPU 3 (accuracy / NVE). No commits. Job ends 03:20 UTC.

## Question
Besides the fused edge block (FP16 operands / fp32 acc already), which remaining TF32/FP32 parts of predict can run
in 16 bit, at what accuracy cost and what speed gain?

## Files (new / changed)
* NEW `dynamis_model/src/dynamis_model/nnp/uma_fused/fp16_patches.py`: per-instance patches, env
  `FP16_PARTS` = comma list of `rad1` (unified radial fc1 [E,288]x[288,512]), `rad2` (radial fc2 4x [E,128]x[128,128]),
  `ede` (edge_degree_embedding rad_func 288->128->128->384), `node` (SpectralAtomwise gate Linear + SO3_Linear 1/2 bmm),
  `all` = all four. `FP16_DT=fp16|bf16`, `FP16_SCALE=1` (custom backward with per-tensor 2^k grad scaling before the
  16-bit cast), `FP16_OUT32=1` (16-bit operands, fp32 outputs). LayerNorm/SiLU math stays fp32 (inputs upcast inside
  the fused inductor kernel), radial hidden h handed to the fused op stays fp32, cuBLAS reduced-precision split-K off.
  Needs RAD_FOLD=1 (radial returns hidden h).
* `benchmarks/uma_fused/e2e_forces.py`: applies `fp16_patches.apply_all` when `FP16_PARTS` is set; env `FP32REF=<pt>`
  prints energy/forces of fairchem-TF32 and fused vs a fairchem eager FP32 reference.
* NEW `benchmarks/uma_fused/make_fp32_ref.py <system> <out.pt>` (fairchem eager, TF32 off). References in
  `/mnt/home/hqin1/data/uma_fused/fp16ref/{ch4_2k_splited,ch4_16k_splited}.pt` (FP32 run-to-run forces 1e-6 / 2e-6).
* `dynamis_model/src/dynamis_model/nnp/uma_fused/dynamis_fused.py::enable_fused`: applies the same patches when
  `FP16_PARTS` is set (used by Dynamis UMAModel -> nve_equil.py).
* Runners: `run_fp.sh <gpu> <tag> <system> [ENV=..]` (canonical e2e command, RAD_FOLD=1, cap+epoch+whole-graph,
  20 iters, perturb 0.05, under the gpu lock) -> `logs/fp16/<tag>_<system>.log`; queues q0*.sh / q3*.sh; run list
  with timestamps `logs/fp16/runs.log`.

## Inventory (TF32 today, 16k, fwd+bwd ms per predict; component profiler, cap+epoch, RAD_FOLD=1;
## logs/fp16/prof_base_ch4_16k_splited.log = this worktree, 51.8 ms/predict, GPU busy 47.6 ms)
Edge block 31.9 (already FP16). Everything else = 15.7 ms busy:
| item | shape | kernel / precision today | 16k ms | 2k ms (rm_prof) |
|---|---|---|---|---|
| radial fc1 (4 layers batched) | [E,288]x[288,512] + bwd dX [E,512]x[512,288] | cutlass TF32 | 0.30+0.36 | ~0.09 |
| radial fc2 x4 | [E,128]x[128,128] fwd + dX | cutlass TF32 | 0.70 | ~0.1 |
| radial LN/SiLU (+bwd) x8 | Triton, fp32 | memory-bound | 3.38 | 0.49 |
| radial fc3 | folded into K0r / dh_gemm (FP16 already) | — | in edge | |
| EDE rad_func fc1 / fc2 / fc3 | 288->128->128->384 | TF32 | 0.30 / 0.18 / 0.35 | ~0.12 |
| EDE scatter fwd/bwd (ede_fused) + LN | Triton fp32 (`ieee`) | memory/latency | 1.83 total EDE | 0.42 |
| Wigner l=2 quaternion einsum | [E,256]x[256,25] + bwd | cutlass_80 s1688 **TF32** | 0.22+0.19 | |
| Wigner other (Triton) + edge prep + edge vectors | fp32 elementwise | | 1.0 + 0.37 + 0.31 | 0.3 |
| node SO3_Linear x8 | [9,N,128]x[9,128,128] bmm + bwd | TF32 | 0.32 | 0.12 |
| node gate Linear x4 | [N,128]x[128,256] | TF32 | 0.06 | 0.06 |
| node RMSNorm x9 / FFN elementwise / balance | Triton fp32 | memory-bound | 3.19 / 0.97 / 0.50 | 0.56/0.20/0.08 |
| embeddings / head | tiny GEMMs [N,128]x[128,128] etc | TF32 | 0.16 / 0.05 | |
=> GEMM-type work outside the edge block is only ~3.0 ms at 16k (~0.6 ms at 2k); the rest is memory-bound fp32
elementwise (norms, LN, scatter, Wigner) which 16-bit GEMM operands do not touch.

## Results (chronological; e2e = canonical harness, accuracy vs fairchem TF32 in-process and vs FP32 reference)
### R1 2k accuracy per candidate (GPU 3 except base/all16 on GPU 0; timings on GPU 3 are not comparable)
| config (2k) | ms | forces rel vs fairchem TF32 | perturbed rel | E diff vs FP32 eV | forces rel vs FP32 | max abs vs FP32 eV/A |
|---|---|---|---|---|---|---|
| fairchem TF32 (ref point) | 21.7-22.8 | (run-to-run 6.3-6.6e-4) | | 0.53-0.54 | 1.43-1.45e-3 | 4.8-5.2e-3 |
| base fused (GPU0) | 9.11 | 8.30e-4 | 3.56e-4 | 0.65 | 1.42e-3 | 5.8e-3 |
| rad1 FP16 | (9.05) | 8.64e-4 | 4.43e-4 | 0.79 | 1.48e-3 | 6.8e-3 |
| rad2 FP16 | (9.07) | 8.84e-4 | 4.01e-4 | 0.40 | 1.54e-3 | 6.8e-3 |
| ede FP16 (incl. last layer) | (9.16) | 8.37e-4 | 4.12e-4 | 0.49 | 1.57e-3 | 6.3e-3 |
| node FP16 | (9.12) | 9.06e-4 | 3.72e-4 | 0.66 | 1.42e-3 | 5.6e-3 |
| all FP16 (v1, GPU0) | **8.90** | 9.34e-4 | 4.93e-4 | 0.85 | 1.61e-3 | 6.7e-3 |
| all **BF16** | (9.08) | **8.31e-3** | 3.32e-3 | **3.50** | **7.38e-3** | **3.9e-2** |
BF16 is ~5x worse on forces (7-bit mantissa on the radial/EDE hidden activations) -> rejected. FP16 adds ~sqrt(1.61^2-1.42^2)
= ~0.8e-3 rel in quadrature on top of the TF32 floor (fairchem TF32 itself is 1.43e-3 off FP32).

### R2 16k timing + accuracy (GPU 0)
| 16k | ms (steady) | forces rel vs fairchem TF32 | perturbed | E vs FP32 eV | forces rel vs FP32 | max abs |
|---|---|---|---|---|---|---|
| fairchem TF32 | 121.0 | (8.4e-4 run-to-run) | | 4.66 | 2.08e-3 | 6.2e-3 |
| base fused | 49.13 (48.91) | 1.06e-3 | 3.45e-4 | 5.80 | 1.99e-3 | 7.3e-3 |
| all FP16 v1 | **48.03 (48.07)** | 1.18e-3 | 5.02e-4 | 7.61 | 2.17e-3 | 7.5e-3 |

### R3 profile 16k all-FP16 v1 vs base (logs/fp16/prof_{all,base}_ch4_16k_splited.log): busy 47.58 -> 46.72
GEMMs halve as expected (FP16 nvjet `hsh` kernels, 400-1060 TF/s): radial fc1 0.66 -> 0.33, 128x128 x5 0.88 -> 0.46,
EDE fc1 0.30 -> 0.15, EDE fc3 0.35 -> 0.18, SO3 bmm 0.32 -> 0.18, gate 0.06 -> 0.035; radial LN/SiLU 3.38 -> 2.93
(fp16 inputs/outputs). BUT new cast passes: EDE fc3 FP16 output -> fp32 for ede_fused (0.25 fwd) and fp32 d radial ->
FP16 (0.34 bwd), x_edge cast pass (EPREP +0.3, partly moved from UNK). Net -0.86 ms busy.
=> v2 (default from 02:10 UTC): EDE fc3 stays TF32 (`FP16_EDE_LAST=0`), saves the two [E,384] cast passes.

### R4 v2 (EDE fc3 kept TF32) — canonical e2e timing on GPU 0, back-to-back
| | 16k ms (steady) | 2k ms (steady) | forces rel vs fairchem TF32 16k / 2k | perturbed 16k / 2k | E vs FP32 16k / 2k (eV) | forces rel vs FP32 16k / 2k |
|---|---|---|---|---|---|---|
| base (TF32 fused) | 49.13 (48.91) | 9.12 (9.09); 9.11 (9.08) | 1.06e-3 / 8.36e-4 | 3.45e-4 / 3.57e-4 | 5.80 / 0.65 | 1.99e-3 / 1.40-1.42e-3 |
| FP16 v1 (all incl. EDE fc3) | 48.03 (48.07) | 8.90 | 1.18e-3 / 9.34e-4 | 5.02e-4 / 4.93e-4 | 7.61 / 0.85 | 2.17e-3 / 1.61e-3 |
| **FP16 v2** | **47.45 (47.28)** | **9.08 (8.91)** | 1.22e-3 / 9.86e-4 | 4.99e-4 / 4.69e-4 | 7.65 / 0.86 | 1.99e-3 / 1.46e-3 |
| FP16 all + FP16_SCALE=1 (2k, GPU 3) | — | (11.65, custom Function slow) | — / 9.65e-4 | — / 5.02e-4 | — / 0.85 | — / 1.46e-3 |
=> 16k -1.7 ms (-3.4 %), 2k -0.05..-0.2 ms (~1-2 %, at the noise level; 2k profile busy 8.74 -> 8.58 ms).
Accuracy: forces vs the FP32 reference are dominated by TF32 (fairchem TF32 itself 1.43e-3 / 2.08e-3); FP16 adds ~3e-4
rel in quadrature (perturbed metric 3.5e-4 -> 4.7-5.0e-4; vs FP32 1.40 -> 1.46e-3 at 2k). Energy: a systematic shift
~ -1e-4 eV/atom (-0.2 eV at 2k, -1.85 eV at 16k; 1.1e-7 rel), same sign/size in every FP16 run; fairchem TF32 itself
is 2.9e-4 eV/atom off FP32. Gradient scaling (FP16_SCALE) does not help -> FP16 dY underflow is not an issue.

### R5 NVE 2k (nve_equil.py fused-graph, 2000 eq + 2000 NVE steps, dt 0.5 fs, GPU 3; logs/fp16/nve_{all,base}.log)
| | Etot drift | slope eV/1000 st | detrended std | max-min | T mean / std | step ms median |
|---|---|---|---|---|---|---|
| base (this worktree) | +0.0009 | +0.0005 | 0.019 | 0.100 | 299.7 / 3.0 | 14.04 |
| FP16 v2 | -0.0089 | -0.0099 | 0.021 | 0.118 | 307.7 / 4.4 | 14.20 |
| NOTES_VALIDATE fused graph (ref) | -0.021 | -0.008 | 0.020 | 0.108 | 301.3 / 4.9 | |
Energy conservation equivalent (|Etot| 2.06e6 eV; all within run-to-run spread). The T mean difference is trajectory
divergence + slow residual relaxation (NOTES_VALIDATE saw 294.8 -> 308.1 K for the same protocol). Step ms on GPU 3
(Simulator, host contention from GPU 0 runs) not a speed measurement.

### R6 per-candidate error ISOLATED: everything else exact FP32 (`--no-tf32`; only the fused edge block is FP16), 2k
`XARGS=--no-tf32 ./run_fp.sh ...` (logs/fp16/n32_*). Reference = fairchem eager FP32 (fairchem compiled FP32 is 1.2e-5 off it).
| config | forces rel vs FP32 | added (quadrature) | max abs eV/A | E vs FP32 eV | perturbed rel |
|---|---|---|---|---|---|
| base (edge block FP16 only) | 5.35e-4 | — | 3.9e-3 | +0.22 | 2.80e-4 |
| rad1 FP16 | 1.01e-3 | **8.6e-4** | 4.6e-3 | -0.23 | 4.43e-4 |
| rad2 FP16 | 6.45e-4 | 3.6e-4 | 4.2e-3 | +0.01 | 3.21e-4 |
| ede FP16 (fc1, fc2) | 6.00e-4 | 2.7e-4 | 3.9e-3 | +0.31 | 2.89e-4 |
| node FP16 | 6.28e-4 | 3.3e-4 | 3.9e-3 | +0.17 | 3.12e-4 |
| all FP16 v2 | 1.14e-3 | 1.0e-3 | 4.8e-3 | +0.46 | 5.26e-4 |
| all BF16 | **1.30e-2** | 1.3e-2 | 5.5e-2 | +3.9 | 3.1e-3 |
For scale: TF32 everywhere except the edge block (today's production mode) is 1.40-1.46e-3 vs FP32, i.e. the FP16 non-edge
GEMMs cost about as much accuracy as TF32 does, and they mostly overlap with it in TF32 mode (R4: 1.40 -> 1.46e-3).
rad1 (fc1 on x_edge = [Gaussian distance basis | src emb | tgt emb]) is the sensitive one: its backward is the
distance-derivative path (dE/dd = sum_k dE/dx_k * dg_k/dd, with cancellation over the Gaussian basis); with plain autograd
dx_k is STORED in FP16 (TF32 stores it fp32) -> R7 tests dX written fp32 (`FP16_BWD32=1`, torch.mm(out_dtype=fp32)).

### R7 variants (2k isolation = --no-tf32; TF32-mode numbers are single samples, base repeats 1.40/1.42/1.42e-3)
| variant | 16k ms | 2k ms | isolation forces rel vs FP32 (2k) | TF32-mode vs FP32 (2k) |
|---|---|---|---|---|
| all v2 + FP16_BWD32=1 (custom Function, dX = dY16 @ W16 stored fp32) | 49.18 (no gain) | 9.16 | 1.03e-3 (v2 1.14e-3) | 1.15e-3 |
| rad1 + BWD32 | — | — | 1.02e-3 (rad1 plain 1.01e-3) | — |
| all + FP16_SCALE=1 (per-tensor 2^k grad scale) | — | 11.65 (slow) | 1.14e-3 (= unscaled) | 1.46e-3 |
| "sel" = rad2,ede,node (rad1 kept TF32) | see R9 | see R9 | **7.26e-4** (+4.9e-4) | — |
=> rad1's extra error is from the FORWARD (x_edge / h_all rounding: FP16 exponent range on the Gaussian-basis tails + FP16
storage of h_all before LN), not from the backward store and not from gradient underflow. Not resolved (next: FP16_OUT32
for rad1 via torch.mm(out_dtype=fp32), and x_edge range check). The custom autograd.Function versions lose the speed-up
(separate bias add / cast passes; inductor does not fuse them into the cuBLAS call).

### R8 IMPORTANT side finding: the l=2 Wigner einsum runs in TF32 today
fairchem `quaternion_to_wigner_d_l2_einsum` = einsum("nabcd,ijabcd->nij") = [E,256]x[256,25] GEMM -> with allow_tf32 it is
`cutlass_80_tensorop_s1688gemm` (TF32): D(l=2) for every edge carries ~1e-3 relative error, from pure geometry.
`FP16_PARTS=wig64` replaces it by an fp64 contraction (prototype; global monkeypatch of
fairchem.core.models.uma.common.quaternion.wigner_d_hybrid.quaternion_to_wigner_d_l2_einsum):
| 2k, TF32 mode, fused | forces rel vs FP32 | max abs | E vs FP32 |
|---|---|---|---|
| base (3 runs) | 1.40-1.42e-3 | 5.3-5.8e-3 | 0.65 |
| wig64 only | **1.17e-3** | 6.0e-3 | 0.44 |
| FP16 all v2 + wig64 | **1.26e-3** | 5.4e-3 | 0.66 |
=> ~0.8e-3 (in quadrature) of today's 1.4e-3 TF32 force error comes from that ONE einsum. Running it exactly (fp32 FMA /
elementwise polynomial; fp64 prototype here) makes "FP16 GEMMs + exact Wigner" MORE accurate than today's path.
NVE 2k (all v2 + wig64, logs/fp16/nve_all_wig64.log): drift -0.049 eV end-start, slope -0.003 eV/1000 st, detrended std
0.021, max-min 0.098, T mean 305.2 (equivalent to base 0.019 / 0.100 and FP16 v2 0.021 / 0.118).
(see also the 16k wig64-only line below)
Repeat samples (2k): wig64 1.15e-3 (r2), all v2 + wig64 1.23e-3 (r2) -> reproducible improvement over base 1.40-1.42e-3.
16k (GPU 0): all v2 + wig64 **48.40 ms (steady 48.34)**, forces vs FP32 1.63e-3 (base 1.99e-3, all v2 1.99e-3), E vs FP32
5.87 eV (base 5.80). The fp64 einsum costs ~+0.95 ms at 16k vs all v2 (47.45): fp64 is only the accuracy probe; an fp32
(non-TF32) version — e.g. the degree-4 polynomial as elementwise FMAs in a Triton/inductor pointwise kernel, or a
`torch.backends.cuda.matmul.allow_tf32=False` island — should cost ~0 (the GEMM is 33 TF/s, launch/memory bound).

 16k wig64 only (TF32 otherwise): 49.80 ms (steady 49.85; base 49.13 -> fp64 probe +0.7 ms), forces vs FP32 **1.58e-3**
(base 1.99e-3), E vs FP32 4.08 eV (base 5.80).

### R9 "sel" = rad2,ede,node FP16 (rad1 kept TF32), GPU 0
16k 47.86 ms (steady 47.81), forces vs FP32 2.16e-3 / vs fairchem TF32 1.15e-3; 2k 9.03 ms (steady 8.94), vs FP32 1.53e-3.
Isolation (R7) +4.9e-4 instead of +1.0e-3 for all. rad1 is worth ~0.4-0.5 ms of the 1.7 ms at 16k.

## Summary table (16k / 2k, ms per predict fwd+bwd, TF32 now vs FP16 operands + fp32 accumulate)
| component | 16k now | 16k FP16 | 2k now | 2k FP16 | isolated force error added (2k, quadrature) | verdict |
|---|---|---|---|---|---|---|
| radial fc1 [E,288]x[288,512] (+dX) | 0.66 | 0.33 | 0.11 | 0.06 | **8.6e-4** (largest) | optional; keep TF32 if accuracy first |
| radial fc2 4x [E,128]^2 (+dX) | 0.70 | 0.37 | 0.11 | 0.06 | 3.6e-4 | convert |
| radial LN/SiLU (memory-bound, follows 16-bit storage) | 3.38 | 2.93 | 0.49 | 0.44 | (incl. above) | follows rad1/rad2 |
| EDE rad_func fc1+fc2 | 0.48 | 0.24 | 0.07 | 0.04 | 2.7e-4 | convert |
| EDE fc3 128->384 | 0.35 | 0.18 (+0.59 cast passes) | 0.06 | | | keep TF32 unless ede_fused reads/writes FP16 |
| node SO3_Linear x8 + gate x4 | 0.38 | 0.21 | 0.18 | 0.11 | 3.3e-4 | convert (tiny gain) |
| Wigner l=2 einsum [E,256]x[256,25] (TF32 today!) | 0.41 | must NOT be 16-bit | 0.07 | | TF32 already costs ~8e-4 | make exact fp32 |
| RMSNorm / FFN / balance / EDE scatter / Wigner Triton / edge prep | ~8.4 | n/a (fp32 elementwise, residual stream) | ~1.5 | | | stay fp32 (fusion, not precision, is the lever) |
| energy head / embeddings | 0.2 | n/a | 0.06 | | | stay fp32 (negligible; energy sum) |
| **e2e (canonical harness)** | **49.13 (48.91)** | **47.45 (47.28)** all v2; 47.86 sel | **9.11 (9.08)** | **8.90-9.08 (8.91)** | all v2: +1.0e-3 isolated; TF32-mode vs FP32 1.41 -> 1.46e-3 | |

## Recommendation
* Convert rad2 + EDE fc1/fc2 + node GEMMs to FP16 operands (fp32 acc, fp16 outputs, LN math fp32): -1.3 ms at 16k
  (-2.6 %), ~-0.1 ms at 2k (noise level: 2k is ~65 % edge block + host-bound remainder). rad1 additionally -0.4 ms at
  16k but it is the accuracy-sensitive layer (forward rounding of the Gaussian distance basis path): include it only
  together with the exact Wigner fix below, which more than pays for it in accuracy.
* BF16: no (forces 7.4e-3 vs FP32 in TF32 mode, 1.3e-2 isolated, max 0.04-0.05 eV/A). Gradient scaling: not needed.
* MUST stay fp32: Wigner / rotation construction (the l=2 einsum is already TF32 and is the single largest TF32 error
  source, ~0.8e-3 of 1.4e-3 -> make it exact), distances / envelope / Gaussian basis (geometry, derivative cancellation),
  RMSNorm / residual stream x [N,9,128], scatter reductions (EDE, edge block outputs), energy head + energy sum.
* Best measured combination: FP16 all v2 + exact l=2 Wigner -> 2k forces 1.23-1.26e-3 vs FP32 (today 1.40-1.42e-3),
  NVE equivalent; speed today with the fp64 probe 48.4 ms 16k (needs an fp32 elementwise Wigner l=2 to reach ~47.4).
* Bigger picture: everything outside the edge block is ~15.7 ms busy at 16k but only ~3 ms of it is GEMM; FP16 can
  only win ~1.5-2 ms. The rest is memory-bound fp32 elementwise (radial LN 2.9, RMSNorm 3.2, EDE 1.8, Wigner 1.0)
  -> kernel fusion (e.g. LN+SiLU into the GEMM prologue/epilogue, fused RMSNorm fwd/bwd) is the lever there, not precision.

## Next steps (not done)
1. fp32 (non-TF32) l=2 Wigner without the fp64 cost: elementwise polynomial kernel or a local allow_tf32=False region
   (inductor reads the flag at compile time: needs a custom op or `torch.backends.cuda.matmul.fp32_precision` per op).
2. rad1 error origin: try FP16_OUT32 (h_all fp32) vs x_edge range (Gaussian tails < 6e-5 subnormal in FP16).
3. ede_fused reading FP16 radial / writing FP16 d radial -> EDE fc3 can go FP16 without the 0.59 ms cast passes.
4. Wire the chosen patches into dynamis_fused.enable_fused as defaults (currently env FP16_PARTS only).

## Implementation status (session 2, 2026-11-25 02:55-03:20 UTC; user approved recommendations 1-4)
DONE (code, in this worktree, uncommitted):
* `fp16_patches.py`: **defaults changed** — `FP16_PARTS` unset = `all,wig32` (rad1, rad2, ede fc1/fc2, node SO3_Linear +
  gate, exact fp32 l=2 Wigner). `FP16_PARTS=off` (or `none`/`0`) disables everything (old TF32 path). Any explicit list
  still works (e.g. `FP16_PARTS=rad2,ede,node,wig32`, `wig64` = fp64 accuracy probe, overrides wig32). EDE fc3 stays TF32
  (`FP16_EDE_LAST=0`), BF16/SCALE/OUT32/BWD32 unchanged (off).
* `dynamis_fused.enable_fused` and `benchmarks/uma_fused/e2e_forces.py` now call `apply_all` unless `FP16_PARTS` is
  off -> Dynamis UMAModel fused path gets the FP16 GEMMs + exact Wigner by default.
* NEW exact l=2 Wigner `_wigner_l2_fp32` (`wig32`): symmetrises C_l2 over the 24 index permutations in fp64 on
  device (tiny, traceable), then D = explicit 35-term sum over the distinct degree-4 monomials
  mult_k * Csym[:,:,a,b,c,d] * (q_a q_b q_c q_d) = pure pointwise fp32 FMAs (no matmul -> no TF32, no gather -> no
  atomics, deterministic), autograd backward. dynamo fullgraph-traceable (a first version with a cached CPU table
  builder failed inside dynamo -> 03:02 runs exit 1; fixed). Global monkeypatch of
  `wigner_d_hybrid.quaternion_to_wigner_d_l2_einsum` (same mechanism as wig64; also affects any fairchem model in
  the same process compiled after the patch, e.g. e2e_forces' perturbed fairchem comparison).
  Microbench (E=580k random unit q, random C, GPU 3, torch.compile): rel err vs fp64 D 1.1e-7 (TF32 einsum 2.9e-4),
  dq 1.7e-7 (TF32 2.9e-4); fwd+bwd 0.87 ms vs TF32 einsum 0.91 ms -> free. Local TF32-off island not needed.

### R10 defaults (all FP16 v2 + wig32) — canonical e2e (`./run_fp.sh <gpu> dflt <sys> FP32REF=...`, no FP16_PARTS set)
| 2k | ms (steady) | forces rel vs FP32 | max abs eV/A | E vs FP32 eV | vs fairchem TF32 | perturbed |
|---|---|---|---|---|---|---|
| base TF32 fused (earlier, R4) | 9.11-9.12 (9.08-9.09) | 1.40-1.42e-3 | 5.3-5.8e-3 | 0.65 | 8.3e-4 | 3.6e-4 |
| all v2 + wig64 (R8) | 9.10 (9.00) | 1.23-1.26e-3 | 5.4e-3 | 0.66 | 1.03e-3 | 4.5e-4 |
| **default (all v2 + wig32), GPU 0** | **9.16 (9.10)** | **1.24e-3** | 6.7e-3 | 0.65 | 1.10e-3 | 4.5e-4 |
| default, isolation `--no-tf32` (GPU 3) | (9.66) | 1.14e-3 (= all v2 isolated 1.14e-3) | 5.4e-3 | 0.47 | | 5.4e-4 |
=> wig32 reproduces the fp64 probe's accuracy (1.24e-3 vs 1.23-1.26e-3); 2k speed = base within noise (single sample).
(logs/fp16/dflt_ch4_2k_splited.log, n32_dflt_ch4_2k_splited.log)
| 16k | ms (steady) | forces rel vs FP32 | max abs | E vs FP32 eV | vs fairchem TF32 | perturbed |
|---|---|---|---|---|---|---|
| base TF32 fused (R4) | 49.13 (48.91) | 1.99e-3 | 7.3e-3 | 5.80 | 1.06e-3 | 3.45e-4 |
| all v2 (R4) | 47.45 (47.28) | 1.99e-3 | | 7.65 | 1.22e-3 | 5.0e-4 |
| all v2 + wig64 (R8) | 48.40 (48.34) | 1.63e-3 | | 5.87 | | |
| **default (all v2 + wig32), GPU 0, single sample** | **49.12 (48.97)** | **1.63e-3** | 6.2e-3 | 5.86 | 1.40e-3 | 4.7e-4 |
=> accuracy as intended (= fp64 probe), but 16k is ~1.7 ms SLOWER than all v2 and ~0.7 ms slower than the fp64 probe,
although the isolated microbench says wig32 fwd+bwd (0.87 ms) <= TF32 einsum (0.91 ms). Not yet understood (single
sample; maybe the inductor backward of the 35-term sum = 35x[E,25] broadcast products reduced over 25 per monomial,
or a fusion change in the surrounding Wigner graph). (logs/fp16/dflt_ch4_16k_splited.log)

## Next steps (session 3)
1. **wig32 16k cost** (top priority): repeat the 16k default run (and `FP16_PARTS=all` = no Wigner fix, and
   `FP16_PARTS=all,wig64`) back-to-back on GPU 0 to confirm the +1.7 ms; then run the component profiler
   (`prof_*` logs, as in R3) to see where the Wigner time goes. Fix options: (a) hand-written backward: dq_a =
   sum_ij dD_ij * dD_ij/dq_a with dD/dq as a degree-3 polynomial (35x4 terms) in one Triton/inductor pointwise kernel
   via a custom autograd.Function or custom op; (b) keep the einsum GEMM but with fp32 (non-TF32) operands via
   `torch.backends.cuda.matmul.fp32_precision="ieee"` scoped (inductor reads it at compile time -> custom op wrapping
   an eager fp32 `torch.mm` [E,35]x[35,25] with allow_tf32 toggled inside); (c) 3xTF32 split (hi/lo) GEMM.
2. Then re-measure 2k + 16k timing (2-3 samples each) and a 2k NVE (nve_equil.py, as R5) with the defaults.
3. Open from session 1: ede_fused FP16 radial in/out (EDE fc3 FP16 without the cast passes); rad1 forward error origin.
State of the code: defaults ON (`FP16_PARTS` unset = all,wig32); `FP16_PARTS=all` gives the faster-but-TF32-Wigner
variant, `FP16_PARTS=off` the old TF32 path.

## Session 3 (2026-11-25 03:26- UTC, GPU 0 timing, GPU 2 NVE / microbench; agent also owns integ this round)
### R11 16k back-to-back, canonical e2e (GPU 0; logs/fp16/s3_{off,all,dflt}_ch4_16k_splited.log)
| 16k | ms (steady) | forces rel vs FP32 | E vs FP32 eV |
|---|---|---|---|
| TF32 (`FP16_PARTS=off`) | 49.04 (49.43) | 2.00e-3 | 5.83 |
| FP16 only (`FP16_PARTS=all`) | 47.46 (47.15) | 1.99e-3 | 7.65 |
| FP16 + wig32 (session-2 default, inductor 35-term) | 49.23 (49.19) | 1.62e-3 | 5.82 |
=> regression +1.8 ms confirmed. Component profile (logs/fp16/prof_s3_dflt.log, profile_e2e_components.py) WIG 3.04 ms
(fwd 1.94 / bwd 1.10) vs 1.00 (0.41 / 0.59) with the TF32 einsum: the inductor FORWARD kernel
`triton_poi_cWIG_fused__to_copy_add_mul_select_unbind_unsqueeze` alone takes 1.64 ms, the backward reduction 0.90 ms
(in the real graph inductor fuses the per-call fp64 C symmetrisation / casts into the per-edge kernel; the isolated
microbench of session 2 did not show it).
### Fix: hand-written Triton fwd + bwd custom op (NEW `uma_fused/wigner_l2.py`, op `dynamis_fused::wigner_l2`)
C35 [35,32] folded once in fp64 and cached (keyed by C_l2 data_ptr); fwd = 35 x 25 fp32 FMAs per edge ([128,32] tile);
bwd 1-D (one edge per thread, dD row in 25 registers, g_k = <dD, C35[k]>, dq = sum_k g_k dmono_k/dq). Generated code
(explicit monomial terms; generator = python snippet in this session's transcript, regenerate by hand if C layout changes).
Kernel times E = 580k (GPU 0): fwd 0.061 ms, bwd 0.055 ms (first 2-D bwd with 35 row reductions: 1.54 ms -> replaced).
Accuracy vs fp64 (random unit q, real C_l2): D 1.16e-7, dq 1.33e-7 (TF32 einsum 3.5e-4 / 2.8e-4); bitwise rerun OK.
`fp16_patches`: `wig32` (default) now = Triton op; old inductor version kept as `wig32i`.
### R12 defaults with the Triton Wigner (GPU 0, logs/fp16/s3b_*)
| | ms (steady) | forces rel vs FP32 | max abs | E vs FP32 eV | perturbed vs fairchem |
|---|---|---|---|---|---|
| 16k default (FP16 + Triton Wigner) | **46.59 (46.53)** | **1.62e-3** | 6.1e-3 | 5.83 | 4.6e-4 |
| 16k default, repeat | 46.76 (46.37) | 1.63e-3 | 5.8e-3 | 5.82 | |
| 16k FP16 only (`all`), repeat | 47.47 (47.38) | 2.00e-3 | 6.9e-3 | 7.65 | |
| 2k default | **9.03 (8.68)** | **1.22e-3** | 4.9e-3 | 0.66 | |
| 2k FP16 only (`all`) | 9.03 (8.94) | 1.46e-3 | 5.7e-3 | 0.85 | |
| 2k TF32 (`off`) | 9.15 (9.15) | 1.39e-3 | 5.9e-3 | 0.64 | |
=> exact-Wigner accuracy at better than FP16-only speed: 16k 46.6-46.8 ms (FP16 only 47.46-47.47, TF32 49.04),
2k 9.03 (TF32 9.15). vs TF32 today: 16k -2.4 ms (-4.9 %), forces vs FP32 2.00e-3 -> 1.62e-3; 2k 1.39e-3 -> 1.22e-3.
Same code merged into integ (NOTES_ROUND5.md there): integ e2e 2k 9.00 ms / 1.23e-3, 16k 47.02 ms / 1.62e-3 (GPU 2).
### R13 NVE 2k, defaults (GPU 2, nve_equil.py 2000 eq + 2000 NVE, logs/fp16/nve_s3_dflt.log)
drift end-start -0.027 eV, slope -0.0098 eV/1000 st, detrended std 0.023, max-min 0.123, T 304.4 +- 4.3 K, step 13.78 ms
(base: +0.0009 / 0.0005 / 0.019 / 0.100; FP16 v2: -0.0089 / -0.0099 / 0.021 / 0.118) -> equivalent.

## State at end of session 3
Defaults (`FP16_PARTS` unset = `all,wig32`, wig32 = Triton op) are the recommended production setting; merged into
`integ` this session (fp16_patches.py, wigner_l2.py, dynamis_fused.enable_fused hook, e2e_forces FP16/FP32REF hooks,
make_fp32_ref.py). This worktree is now superseded by integ for library work.
Open (unchanged): rad1 forward error origin; ede_fused FP16 radial in/out (EDE fc3 FP16 without the cast passes).
Note: the Wigner patch is a GLOBAL monkeypatch of fairchem's `wigner_d_hybrid.quaternion_to_wigner_d_l2_einsum`:
any fairchem model traced after enable_fused/apply_all in the same process (e.g. the stock comparison model in
e2e_forces / dynamis_md --compare) also gets the exact Wigner.
