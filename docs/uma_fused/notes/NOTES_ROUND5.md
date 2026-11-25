# NOTES_ROUND5 — FP16 Wigner fix, fp16 -> integ merge, padded halo exchanger default

Agent session 2026-11-25 03:26- UTC (job 237536 ends 05:24). GPUs 0 (fp16 worktree timing), 1, 2 (integ, `wt_env_m.sh`).
No commits. Logs: `integ/logs/round5/` (runs.log = timestamps, b*.sh = batch scripts), `fp16/logs/fp16/` (s3*, prof_s3*,
nve_s3*, runs.log). Backups of every overwritten integ file: `integ/logs/round5/backup/*.pre_round5.py`
(uma.py, dynamis_fused.py, e2e_forces.py, symm_exchanger_padded.py, fused_block_v3.py, dist_md.py).

## TL;DR
* **Part 1 (FP16)**: the 16k regression of the exact-Wigner default was the inductor-generated kernel of the 35-term
  l=2 Wigner (fwd 1.64 ms + bwd 0.90 ms per predict at 16k, profile). Replaced by a hand-written Triton fwd+bwd
  custom op (`uma_fused/wigner_l2.py`, op `dynamis_fused::wigner_l2`; fwd 0.061 ms, bwd 0.055 ms at E = 580k,
  1.2e-7 rel vs fp64, deterministic). New defaults (FP16 GEMM groups + exact Wigner): **16k 46.59 / 46.76 ms**
  (FP16-only 47.46 / 47.47, TF32 49.04), forces vs FP32 **1.62-1.63e-3** (TF32 2.00e-3); **2k 9.03 ms, 1.22e-3**
  (TF32 9.15 ms, 1.39e-3). 2k NVE (2000 eq + 2000 NVE) equivalent to base. Details: `fp16/NOTES_FP16.md` session 3.
* **Part 2 (merge)**: fp16 -> integ done (only 4 fp16-side files differed; integ-side changes kept). integ single-GPU
  tests 4/4 pass; integ e2e 2k 9.00 ms / 1.23e-3, 16k 47.02 ms / 1.62e-3 (GPU 2).
* **Part 3 (padded halo)**: W=1 regression clean; `DYNAMIS_PAD_HALO` now DEFAULT ON for multi-GPU single-node graph
  mode (`DYNAMIS_PAD_HALO=0` disables); unit test ALL OK; 2-GPU 2k MD 1000 steps: captures **2** per rank, mean step
  16.36 ms. Stretch done: shared halo set-up plan across the 10 exchangers -> initialize_buffers **7.0 -> 1.6 ms**,
  rebuild step 24.9 -> 19.2 ms, mean step 16.36 -> 14.99 ms (TF32); with all round-5 defaults (FP16 too) **13.97 ms**.
* **Extra**: long 2-GPU runs had a one-off ~15-17 s step = fused-op node-capacity re-allocation (N_full regrowth of the
  padded ghosts > N_cap = 1.15 N) -> kernel re-compile. Padded multi-GPU mode now uses node headroom 1.5
  (`DYNAMIS_UMA_CAP_N_HEADROOM` overrides): 2k W=2 3500 steps mean step 19.69 -> **15.04 ms**, no stall.
  5000-step 2-GPU NVE: energy conservation equivalent FP16 vs TF32 (slopes |<= 0.01| eV/1000 steps, std 0.033-0.036).
* Changed integ files (backups in logs/round5/backup/): uma.py, comm/symm_exchanger_padded.py,
  uma_fused/{dynamis_fused.py, fused_block_v3.py}, benchmarks/uma_fused/{e2e_forces.py, dist_md.py}; new:
  uma_fused/{fp16_patches.py, wigner_l2.py}, benchmarks/uma_fused/{make_fp32_ref.py, gen_wigner_l2_kernels.py}.

## Part 1 — FP16 16k regression (fp16 worktree, GPU 0)
R11 back-to-back 16k canonical e2e (`./run_fp.sh 0 <tag> ch4_16k_splited [FP16_PARTS=..] FP32REF=...`):
TF32 (`off`) 49.04 ms, FP16 only (`all`) 47.46, FP16 + session-2 wig32 (inductor) 49.23 -> +1.8 ms confirmed.
Profile (`profile_e2e_components.py`, logs/fp16/prof_s3_dflt.log): WIG component 3.04 ms (fwd 1.94 / bwd 1.10) vs
1.00 ms with the TF32 einsum; one inductor pointwise kernel `triton_poi_cWIG_fused__to_copy_add_mul_select_unbind_...`
= 1.64 ms, its backward reduction 0.90 ms. (Isolated microbench in session 2 did not reproduce it: in the real graph
inductor fuses the per-call fp64 coefficient symmetrisation / casts into the per-edge kernel.)
Fix = `dynamis_model/src/dynamis_model/nnp/uma_fused/wigner_l2.py` (NEW):
* C35 [35, 32] (35 distinct degree-4 monomials x 25 entries, padded) folded once in fp64 from fairchem's C_l2 and
  cached by data_ptr inside the op (eager, opaque to dynamo -> no per-call fold).
* fwd Triton: [128 edges, 32] tile, 35 explicit fp32 FMA terms; bwd Triton 1-D: one edge per thread, dD row in 25
  registers, g_k = <dD, C35[k]>, dq_v += g_k * d(mono_k)/dq_v (explicit). No atomics, bitwise reproducible.
  (A 2-D backward with 35 row reductions took 1.54 ms -> replaced by the 1-D form, 0.055 ms.)
* `torch.library.custom_op` + `register_fake` + `register_autograd` (bwd is its own custom op) -> works under
  torch.compile fullgraph and inside the whole-call CUDA graph.
* `fp16_patches.py`: `wig32` (default) = the Triton op; the inductor version kept as `wig32i`; `wig64` = fp64 probe.
Profile after the fix (logs/fp16/prof_s3c_dflt.log): WIG 3.04 -> **0.50 ms** (fwd 0.28 / bwd 0.22; TF32 einsum path
1.00), GPU busy per predict 48.08 -> 45.74 ms.
R12 timings (GPU 0, single runs, canonical harness):
| | 16k ms (steady) | 16k forces vs FP32 | 2k ms (steady) | 2k forces vs FP32 |
|---|---|---|---|---|
| TF32 (`FP16_PARTS=off`) | 49.04 (49.43) | 2.00e-3 | 9.15 (9.15) | 1.39e-3 |
| FP16 only (`all`) | 47.46, 47.47 | 1.99-2.00e-3 | 9.03 (8.94) | 1.46e-3 |
| **default (FP16 + Triton Wigner)** | **46.59, 46.76** | **1.62-1.63e-3** | **9.03 (8.68)** | **1.22e-3** |
NVE 2k defaults (GPU 2, `validate/nve_equil.py fused-graph ch4_2k_splited 2000 2000`, logs/fp16/nve_s3_dflt.log):
drift -0.027 eV, slope -0.0098 eV/1000 st, detrended std 0.023, max-min 0.123, T 304.4 +- 4.3 K (base +0.0009 /
0.0005 / 0.019 / 0.100; FP16 v2 -0.0089 / -0.0099 / 0.021 / 0.118) -> equivalent.

## Part 2 — merge fp16 -> integ
Diff method: `diff -rq` over dynamis_model/src, dynamis/src, dynamis_state/src, benchmarks/uma_fused + mtimes
(fp16 copied ~01:48): fp16-side changes were ONLY fp16_patches.py (new), wigner_l2.py (new, this session),
make_fp32_ref.py (new), dynamis_fused.py (apply_all hook in enable_fused), e2e_forces.py (apply_all hook + FP32REF
print). Every other differing file (exchanger.py, symm_exchanger.py, graphed_predict.py, uma.py, dist_bench.py,
dist_md.py) was newer in integ (multi-GPU fixes, halo padding, `_pad_nodes`) -> integ versions kept.
Applied: copied fp16_patches.py, wigner_l2.py, make_fp32_ref.py; inserted the enable_fused hook only (integ's
`_pad_nodes` override kept); e2e_forces.py patched (integ == fp16 apart from the hunks).
=> In integ the Dynamis fused path (UMAModel -> enable_fused) now runs FP16 non-edge GEMMs + exact Triton Wigner by
default; `FP16_PARTS=off` restores the TF32 path.
Verification:
* `pytest dynamis_model/tests/test_uma_pbc_offsets.py dynamis_model/tests/test_uma_fused_single_gpu.py` (GPU 1,
  DYNAMIS_DATA_DIR=.../exp_datasets/baselines; without it 3 tests skip): **4 passed** (logs/round5/pytest_single.log).
* e2e canonical (GPU 2, logs/round5/e2e_*.log): 2k **9.00 ms (8.81)**, forces vs FP32 1.23e-3, vs fairchem
  perturbed 4.6e-4; 16k **47.02 ms (46.63)**, 1.62e-3, perturbed 4.6e-4 (GPU 2 ran next to pytest on GPU 1).

* W=1 Dynamis (`dynamis_md.py --system ch4_2k_splited --compare --bench 20 --graph`, all defaults, GPU 1,
  logs/round5/w1_all_cmp_graph_2k.log): fused UMAModel.__call__ 13.59 ms (TF32 run this session 13.59 -> no change at
  2k W=1, host-bound), Simulator.step 14.50 ms; forces fused vs stock (stock = TF32 incl. TF32 Wigner) 1.08e-3
  (TF32 fused: 8.3e-4; the difference is the FP16 + exact-Wigner change, which moves fused CLOSER to FP32).
  First call 80 s here (cold inductor cache for the new graph: the later all-defaults dist_bench had first 53.6 s;
  cold Triton compile of the two Wigner kernels is only 3.1 + 2.3 s).

## Part 3 — padded halo exchanger default (integ, GPUs 1,2)
* W=1 regression (`DYNAMIS_PAD_HALO=1 python benchmarks/uma_fused/dynamis_md.py --system ch4_2k_splited --compare
  --bench 20 --graph`, logs/round5/w1_pad_cmp_graph_2k.log): forces fused vs stock 8.33e-4 (before 8.40e-4), fused
  13.59 ms/call (12.96-13.49 in earlier sessions, host noise), cap stats identical -> W = 1 unaffected (never selects
  the padded exchanger).
* DEFAULT ON: `uma.py::_default_exchanger`: `DYNAMIS_PAD_HALO` != "0" -> PaddedSymmMemExchanger for graph mode,
  W > 1, single node. `DYNAMIS_PAD_HALO=0` -> unpadded SymmMemExchanger. Headroom env DYNAMIS_PAD_HALO_HEADROOM (1.3).
* `test_padded_exchanger.py` (2 ranks): ALL OK both ranks (bitwise eager + graph replay across re-setups, realloc).
* 2-GPU MD 2k, 1000 steps, rebalance 250, no env set, FP16 off (logs/round5/md_2k_dflt.log): captures **2** per rank,
  step median 14.24 ms, rebuild/repartition step 24.9 ms (rebuild 10.9, of which initialize_buffers 7.0), mean step
  16.36 ms, Etot drift +0.081 eV, slope -0.003 eV/1000 st, std 0.061 (V7a: 2 / 13.60 / 23.8 / 15.63 / +0.108 / 0.059).

* dist_bench recapture test with the shared plan (FP16 off; logs/round5/rc_share_2k.log, cmp_rc_share_2k.log):
  captures 1 -> 2 at A (E_cap growth, as before) -> **2 after B (rebuild_halo) and C (repartition)**; forces vs the
  round-4 padded run 3.9e-4 rel / energy 7e-3 eV, vs the unpadded run 3.6e-4 / 1.5e-2 eV (fused rounding level);
  ms/call median 12.40 (round-4 padded 13.27).

* dist_bench W=2 whole-call graph with ALL round-5 defaults (FP16 + Triton Wigner + padded + shared plan;
  logs/round5/all_fg_{2k,16k}.log, cmp_all_*.log). Accuracy vs the fairchem eager FP32 reference
  (/mnt/home/hqin1/data/uma_fused/fp16ref/*.pt, same atom order as the dumps; offline numpy check):
  | W=2 | ms/call median | forces rel vs FP32 | vs W=1 TF32 eager ref | round-4 padded TF32 graph vs FP32 | W=1 TF32 eager vs FP32 |
  |---|---|---|---|---|---|
  | 2k | 13.65 (round 4: 13.27 / unpadded 13.15; noise level) | **1.20e-3** | 1.07e-3 | (recapture-test dump, n/a) | 1.39e-3 |
  | 16k | **34.10** (round 4 padded 35.48) | **1.58e-3** | 1.39e-3 | 1.90e-3 | 1.98e-3 |
  (the larger difference vs the W=1 TF32 reference is expected: that reference carries the TF32 Wigner error; vs FP32
  the defaults are the most accurate path measured.)

### Stretch: shared halo set-up across the exchangers (DONE)
`symm_exchanger_padded.py`: `begin_setup_round()` / `end_setup_round()`; inside a round the all_gather of the
offsets (+ host copy), the padded send-index content and real_rows / pad_rows are computed by the first exchanger
and reused by the other 9 (keyed by round, partition_info identity, caps, device); pad_rows from a host mask (no
device nonzero sync); real_rows from the all-gathered host recv offsets. Each exchanger still copies the index
content into its own persistent send-index tensor (graph-visible address). `uma.py::initialize_buffers` opens a round
only when all 10 exchangers are padded (all ranks call it -> collective count stays symmetric). Direct
setup_exchanger calls outside a round (unit test) compute everything per exchanger as before.
| 2k W=2 MD, 1000 steps, rebalance 250 | padded, per-exchanger set-up | **padded + shared plan** | + FP16 defaults (all round-5 defaults) |
|---|---|---|---|
| captures per rank | 2 | 2 | 2 |
| initialize_buffers median | 7.0 ms | **1.6 ms** | 1.5 ms |
| rebuild_halo median | 10.9 ms | 5.7 ms | 5.3 ms |
| rebuild step median | 24.9 ms | 19.2 ms | 18.2 ms |
| step median | 14.24 ms | 13.89 ms | **13.16 ms** |
| mean step (steps 1+) | 16.36 ms | 14.99 ms | **13.97 ms** |
| Etot drift / slope / std (eV) | +0.081 / -0.003 / 0.061 | +0.078 / -0.002 / 0.059 | +0.199 / +0.028 / 0.063 |
(logs/round5/md_2k_{dflt,share,all}.log; unpadded R16 of NOTES_INTEG_M: 46 captures / 400 steps, mean 21.0 ms.)
The all-defaults run's end-start drift (+0.20 eV) is a single-sample difference ~3 std; slope 0.028 eV/1000 steps
and max-min 0.36 eV (0.31-0.33 TF32) -> no sign of a conservation problem; check on a longer run.

### 16k W=2 MD, all round-5 defaults, 1000 steps, no rebalance (logs/round5/md_16k_all.log)
| 16k W=2 NVE 1000 steps | unpadded (NOTES_INTEG_PAD md_16k) | padded h 1.3 (V7b, TF32) | **round 5 defaults** |
|---|---|---|---|
| captures per rank | 129 | 4 | 4 |
| initialize_buffers median | ~4.5 ms | 7.0 ms | **1.6 ms** |
| rebuild step median | 89.1 ms | 47.2 ms | **40.8 ms** |
| step median | 36.45 ms | 36.23 ms | **35.17 ms** |
| mean step (steps 1+) | 45.17 ms | 39.33 ms | **37.99 ms** |
| Etot drift / std | +1.84 / 0.48 eV | +1.88 / 0.49 eV | +1.98 / 0.49 eV |
(remaining 3 re-captures = ghost-capacity / E_cap regrowth while the ghost count drifts up; one ~0.85 s one-off step.)

### 5000-step 2-GPU NVE, 2k, rebalance 250 (logs/round5/md5k_2k_{all,off}.log; ran back to back)
| | all round-5 defaults (FP16) | FP16 off (TF32) |
|---|---|---|
| captures per rank / halo events | 7 / 653 | 7 / ~650 |
| step median / p99 | 14.29 / 73.6 ms | 14.04 / 22.4 ms |
| steps > 2x median | **1218** (steps ~309-2750) | 25 (repartition steps + 3) |
| max step (one-off recompile at a capacity regrowth) | 16.5 s (step 2750) | 14.8 s |
| mean step (steps 1+) | 25.95 ms | 17.92 ms |
| Etot drift end-start / slope / detrended std / max-min (eV) | +0.062 / -0.0055 per 1000 / 0.035 / 0.38 | +0.127 / -0.0022 per 1000 / 0.033 / 0.31 |
Energy conservation: equivalent over 5000 steps (both flat slopes, std 0.033-0.035 eV of |Etot| 2.06e6).
**Repeat of the defaults run (b10, logs/round5/md5k_2k_all_r2.{log,npz}, halo5k_all_r2_r?.npz)**: 24 slow steps
(repartition steps + 3), step median **13.79 ms** (TF32 14.04), p99 21.7, mean step 18.11 ms (14.71 without the
one-off), drift +0.17 eV, slope +0.0074 eV/1000 st, detrended std 0.034, max-min 0.37 -> the first run's slow stretch
was environmental (it overlapped a cold-compile test on GPU 0 and the dataset agent's GPU 3 job; not reproducible).
One-off ~15-17 s step in BOTH precisions (TF32 too): at the 2nd N_full change of the run (padded ghost capacity
regrowth; step 3377 here: N_full 1746 -> 1951 on rank 0; the 1st change at step 698 cost only a 74 ms re-capture).
Diagnosis (04:10-04:18): `TORCH_LOGS=recompiles` run (logs/round5/md4k_recomp.log): no dynamo recompile after
start-up, yet the one-off step (2863 there, 16.4 s) is present. dist_md now logs every re-capture (step, ms, realloc
flag) (logs/round5/md35_recap.log): re-captures at 698 / 1330 / 1397 / 1500 cost 63-74 ms, the one at 2905 costs
15.6 s. Cause: the fused op's own node capacity (fused_block_v3._cap_topology: N_cap = N * CAP_HEADROOM(1.15)):
rank 0 N_full 1558 -> 1746 (< N_cap 1792, cheap) -> 1938 (> 1792) => op re-allocation inside the re-capture warm-up
=> new buffer shapes => CuTe/Triton kernel re-compile (~15 s). (rank 1: 1671 -> 1767 -> 2016 > 1922.)
Mitigation added (env only, default unchanged): `DYNAMIS_UMA_CAP_N_HEADROOM` (default = CAP_HEADROOM 1.15);
Tests:
* b13, 2k W=2 3500 steps rebalance 250, `DYNAMIS_UMA_CAP_N_HEADROOM=1.5` (logs/round5/md35_nh15.log): **no slow step**
  (max 1155 ms = the one-off first rebuild_halo), 8 re-captures all 61-71 ms, mean step **14.61 ms** (same run with
  1.15: 19.69 ms incl. the 15.6 s step), step median 13.12 (13.93), Etot slope +0.0047 eV/1000 st, std 0.039.
* b14, W=1 16k canonical e2e on GPU 0 (logs/round5/e2e16k_nh*.log): 1.5 -> 46.96 ms (steady 46.91), 1.15 -> 46.55
  (46.52): bigger node buffers cost ~0.4 ms at W=1 (single samples).
=> `uma.py::_default_exchanger` raises `fused_block_v3.CAP_N_HEADROOM` to >= 1.5 when it selects the padded exchanger
   (multi-GPU single-node graph mode) unless DYNAMIS_UMA_CAP_N_HEADROOM is set; W = 1 keeps 1.15. (If a caller passes
   an explicit exchanger class, set the env var.)
* b15 verification, no env (logs/round5/md35_final.log): 2k W=2 3500 steps rebalance 250: 7 re-captures, all 65-80 ms,
  max step 1293 ms (first rebuild_halo one-off), step median 13.55, **mean step 15.04 ms**, Etot slope -0.0098 eV/1000
  st, detrended std 0.039, max-min 0.37 eV.
* b15 16k W=2 1000 steps, no rebalance, all defaults (logs/round5/md_16k_final.log): 4 captures (re-captures 88-95 ms,
  no stall; md_16k_all had a 0.85 s step), step median 35.39 ms, **mean step 37.07 ms** (md_16k_all 37.99, V7b 39.33,
  unpadded 45.17), Etot drift +2.06 eV, std 0.49 eV (before: +1.84..+1.98 / 0.48-0.49).

## Open items
1. The fused op still re-compiles (~15 s) whenever it re-allocates (N > N_cap, E > E_cap, tiles): N headroom now 1.5
   in multi-GPU mode; a shape-generic kernel cache (compile once per capacity bucket, or dynamic shapes in the CuTe
   kernels) would remove the stall for good. E_cap regrowth was not observed in these runs.
2. FP16 open items: rad1 forward error origin; ede_fused FP16 radial in/out.
3. Halo: phase 2 (local padding / owned mask) only if repartitions change n_local (W > 2, METIS/KD-tree); first
   rebuild_halo of a run still costs ~0.8 s one-off; ghost-count drift (+30-60 % / 1000 steps) unexplained.
4. The Wigner patch is a global fairchem monkeypatch (affects any fairchem model compiled later in the process).
