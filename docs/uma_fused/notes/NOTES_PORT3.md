# NOTES_PORT3 — big + ovh + det ported into integ

port3 agent, 2026-11-25 16:47-17:30 UTC (job 238001), worktree `integ`, all 4 GPUs. No commits.

## TL;DR
* All three ported; 3-way merges of uma.py / graphed_predict.py / dynamis_fused.py had 0 textual conflicts (disjoint hunks).
* pytest 4/4 pass (+ skin variant 1/1). W=1 fused graph: 2k 11.85-12.05 ms, 16k 49.46-49.94 ms/call (was 12.5-13.1 / 53.2-54.2);
  accuracy vs FP32 ref unchanged (16k 1.46e-3, 2k 1.51e-3); bitwise across processes (2k, 16k, 32k) with a warm cache.
* 32k 93.0 ms, 64k 183.5 ms single GPU, no crash, 1.49e-3 vs big's eager reference. W=2 16k 33.8 ms, W=4 22.0 ms; 6.8e-4 / 7.0e-4 vs W=1.
* Skin 1.0 2k NVE 1000 st: 8.35 ms/step (exact 12.19), drift +0.004 eV.
* NEW finding: cross-process bitwise reproducibility depends on the inductor autotune cache (cold caches -> different
  Triton configs -> ~5-6e-4 force differences). See (d).

## What was merged
Base check first: every integ file the three worktrees touched was still byte-identical to each worktree's pre-edit
backup (`big/logs/big/*.orig` + the `integ/...` side of `big_fix.patch`, `ovh/logs/ovh/backup/*.pre_ovh.py`,
`det/logs/det/backup/*.pre_det.py`) -> integ had not moved since 15:40, so a plain 3-way merge with base = current integ.
Pre-port copies of every overwritten integ file: `logs/port3/backup/` (uma.py, graphed_predict.py, dynamis_fused.py,
fairchem_patches.py, fused_block_v3.py, k0r_cute.py, k1_cute.py, gpu_pack.py, dist_bench.py).

| source | files (dynamis_model/src/dynamis_model/nnp/...) | how |
|---|---|---|
| big | uma_fused/fairchem_patches.py (`patch_fairchem_triton_int64`), fused_block_v3.py (shared CUDA-graph pool > 1M edges, `release_inner_graphs`), k0r_cute.py / k1_cute.py (Int64 offsets), benchmarks/uma_fused/dist_bench.py (`--settings turbo_ac/tf32eager_ac`), NEW benchmarks big_fused.py / big_mem.py / big_repro.py | copied (only big touched them) |
| ovh | uma_fused/gpu_pack.py (chunked packer, default), NEW benchmarks ovh_bench.py / test_pack_chunk.py / test_skin_nl.py | copied |
| det | NEW nnp/det_ops.py (`dynamis::pos_diff`), NEW benchmarks/uma_fused/det/ (bench_det_ops.py, det_probe.py) | copied |
| big + ovh + det | nnp/uma.py | `git merge-file` integ<-big<-ovh<-det, base = integ: **0 conflicts** |
| big + ovh + det | uma_fused/graphed_predict.py | same: **0 conflicts** |
| ovh + det | uma_fused/dynamis_fused.py | same: **0 conflicts** |
| NOTES | NOTES_BIG.md, NOTES_OVH.md, NOTES_DET.md copied into integ root | |

`.wt_site/sitecustomize.py` differs only in the worktree path -> integ's kept.

### Overlaps (textually disjoint hunks; checked by reading the merged diff)
* uma.py: det (gamma=0 `_get_rotmat_and_wigner`, column-sum balance, `pos_diff` edge vectors, fixed-order element refs),
  big (`DYNAMIS_FAIRCHEM_I64` -> `patch_fairchem_triton_int64()` at model load), ovh (W=1 exchanger shortcut
  `DYNAMIS_W1_SHORTCUT`, skin list `DYNAMIS_UMA_SKIN`, `num_systems = 1`, AtomicData without validate
  `DYNAMIS_FAST_ATOMICDATA`). Different functions / blocks, no shared lines.
* graphed_predict.py: det (`_balance_masked_batched` + `undo_refs` single-system sums), ovh (`prepadded` branch in
  `__call__`), big (release inner graphs + `empty_cache` before the whole-call capture when E > `V3._SHARED_POOL_MIN_EP`,
  `DYNAMIS_UMA_BIG_CAPTURE`). Disjoint.
* dynamis_fused.py: det (`patch_gate_activations`, `DYNAMIS_DET_GATE`) in `install`, ovh (`SkinNeighborList` appended).
* Semantic interactions considered: ovh's skin list uses an integer `index_add_` (deterministic) and keeps det's sums;
  ovh's W=1 shortcut / `num_systems = 1` are gated on `world_size == 1` / single system -> W>1 checked below (d).
  big's shared graph pool only engages above 1M padded edges (32k+); skin + 32k not combined (untested).

## Verification (all logs / dumps / scripts in `logs/port3/`; runs.log = timestamps; b.sh c*.sh d*.sh e*.sh f.sh = exact commands)
Data `DYNAMIS_DATA_DIR=/mnt/home/hqin1/data/uma_fused/ch4_mixed_eq` except (a) (the tests read `ch4_2k_splited.xyz`).
dist_bench = `torchrun --nproc_per_node=W benchmarks/uma_fused/dist_bench.py --system <s> --fused --graph --exchanger default
--iters 20 --warmup 3 --clean-exit --dump <npz>`; one run per GPU at a time unless noted.

### (a) imports + single-GPU pytest — PASS
* All touched modules import (uma, det_ops, dynamis_fused, graphed_predict, k0r_cute, k1_cute, gpu_pack, patch_fairchem_triton_int64).
* NOTE: with `DYNAMIS_DATA_DIR=.../ch4_mixed_eq` the tests SKIP (they need `ch4_2k_splited.xyz`); run with
  `DYNAMIS_DATA_DIR=/mnt/home/hqin1/git/Dynamis/experiments/exp_datasets/baselines`:
  `pytest dynamis_model/tests/test_uma_pbc_offsets.py dynamis_model/tests/test_uma_fused_single_gpu.py` **4 passed** (146 s);
  `DYNAMIS_UMA_SKIN=0.5 pytest .../test_uma_fused_single_gpu.py` (skin list + 30 Verlet steps) **1 passed** (a_pytest2.log).

### (b) UMAModel fused graph W=1, 2k / 16k (GPU 3)
| | 2k (E 69092) | 16k (E 557738) |
|---|---|---|
| ms/call median, run A / B | 11.85 / 12.05 | 49.94 / 49.46 |
| before port (NOTES_4GPU / NOTES_OVH "before") | 12.5-13.1 | 53.2-54.2 |
| process A vs process B | **bitwise** (forces + energy) | **bitwise** |
| vs FP32 ref: dE eV / F rel / F max | -0.270 / 1.51e-3 / 7.1e-3 | -2.053 / 1.46e-3 / 1.1e-2 |
| pre-port default (fp32ref `dflt`) | -0.271 / 1.45e-3 / 7.2e-3 | -2.129 / 1.47e-3 / 1.1e-2 |
2k vs FP64 ref: -0.271 eV / 1.51e-3 (det's gamma=0 gives 1.505e-3 vs random 1.480e-3 at 2k: same accuracy, NOTES_DET).
Compare: `python benchmarks/uma_fused/cmp_ref_mixed.py /mnt/home/hqin1/data/uma_fused/fp32ref_mixed logs/port3/cmp p3A p3B p3W2`.

### (c) >= 32k single GPU (big fix) — PASS, no crash
| | 32k (N 31968, E 1.088M) | 64k (N 64008, E 2.243M) |
|---|---|---|
| ms/call median (alone on its GPU) | **93.04** (big: 97.4) | **183.49** (big: 193.2) |
| vs big's fairchem eager i64 ref (d32_eager_w1 / d64_eagerac_w1) F rel / max | 1.498e-3 / 1.28e-2 | 1.486e-3 / 1.17e-2 |
| vs big's own fused-graph dump (pre-det, random gamma) | 7.2e-4 (= gamma change) | - |
| process A vs B (32k) | **bitwise** | not repeated |
(c_32k_B ran concurrently with the d2 W=2 run on GPU 3 -> its 104 ms is contended, ignore.)

### (d) W=2 fused graph 16k (GPUs 1,2) — works, ovh defaults did not break W>1
* ms/call median 33.81 (both ranks; NOTES_4GPU W=2 33.82); repeat (GPUs 0,3, partly overlapping another run) 34.38.
* W=4 16k (k.sh, all 4 GPUs, warm cache except new W=4 shapes): **21.97 ms/call** (NOTES_4GPU 22.53), forces vs W=1
  7.0e-4 rel, max 5.9e-3, dE -0.053 eV (NOTES_4GPU W=4 vs W=1 7.2e-4). Clean exit.
* forces W=2 vs W=1 (b_16k_A): **6.8e-4 rel**, max 4.9e-3 eV/A, dE +0.043 eV (= the TF32/FP16 rounding spread of a
  different partition; NOTES_4GPU W=2 vs W=1 7.3e-4). vs FP32 ref: -2.096 eV / 1.47e-3 (same as W=1).
* W=2 run-to-run (separate processes, ch4_16k_mixed, forces after the timed loop):
  | pair | result |
  |---|---|
  | integ defaults: d_16k_w2b (iters 20), g_A, g_B (iters 10, run simultaneously on GPUs 0,3 / 1,2) | **all 3 bitwise** (E -16503707.690266) |
  | d_16k_w2 (FIRST W=2 run after the port: cold compile, concurrent with other compiles) vs the 3 above | energy bitwise, forces **3.7e-5 rel, max 1.1e-3 eV/A** |
  | det worktree code (pre-merge) f_det_A vs f_det_B | bitwise (E -16503707.698079) |
  | integ, `DYNAMIS_UMA_PACK_CHUNK=0` (ovh chunked packer off) f_pc0_A vs B | bitwise, and **bitwise == det worktree** (same E, same forces up to the packer) |
  => the merge reproduces det's W=2 numbers exactly when the packer is the same; the chunked packer only changes the
  tile layout (E 0.008 eV different, deterministic). The one outlier (forward identical, backward different) is
  unexplained: candidates (1) inductor/Triton autotune choosing a different backward kernel on a cold cache,
  (2) `index_add_` atomics in the exchanger feature-pull backward (`comm/exchanger.py:312`,
  `comm/symm_exchanger.py:120`, `symm_exchanger_padded.py:174`) with duplicate send indices, whose ulp noise is
  amplified by the later TF32/FP16 backward layers. det did not touch W>1 paths.
* **Cold-cache test -> root cause = inductor's cached autotune choices, not W>1 and not the merge** (h.sh / j.sh,
  fresh `TORCHINDUCTOR_CACHE_DIR` + `TRITON_CACHE_DIR` per process, in the scratchpad):
  | run (fresh caches) | result |
  |---|---|
  | W=2 h_A vs h_B (simultaneous) | forces **5.5e-4**, energy 7.8e-3 eV; h_A == energy of g/d (-...690266), h_B == energy of det/pc0 (-...698079) |
  | W=1 j_A vs j_B (simultaneous) | bitwise; but vs b_16k_A (shared warm cache `/tmp/torchinductor_hqin1`) forces **6.3e-4**, dE 0.045 eV |
  inductor `*.best_config` files written by the two cold runs: W=2 38 of 210 kernels chose a different config
  (XBLOCK / R0_BLOCK / warps; timing-based pick), W=1 12 of 123. Reduction configs change the summation order ->
  ~6e-4 force differences (the det-level amplification of 1e-7 noise). So det's "bitwise across processes" holds
  for processes that share the SAME inductor cache (any later run reuses the cached choice: every warm-cache pair
  here was bitwise); two machines / a cleared cache give ~6e-4. Fix options (not done): ship / pin the inductor cache,
  or force a single config (`torch._inductor.config` e.g. disable pointwise/reduction autotune or `deterministic`
  mode in recent torch). The d_16k_w2 outlier = first W=2 compile after the port (cache miss): its 2 ranks autotuned independently
  and wrote the same cache keys; later runs read the one surviving file (consistent with, not proven by, the data).

### (e) skin list (DYNAMIS_UMA_SKIN=1.0), 2k NVE 1000 steps dt 0.5 fs (GPU 2, ovh_bench.py --md 1000)
| | step median / mean ms | Etot drift / slope per 1000 st / detrended std / max-min (eV) | nbr stats |
|---|---|---|---|
| skin 1.0 fast path | 8.35 / 8.55 | +0.0042 / +0.020 / 0.0195 / 0.111 | 50 builds (49 in place), 0 fallbacks |
| exact list (SKIN=0) | 12.19 / 12.26 | +0.0057 / +0.0001 / 0.0199 / 0.092 | - |
(ovh: skin 1.0 2000 st 8.43 / 8.63.) Per-call same-state bench (ovh_bench --bench 30, skin 1.0): 2k 8.09-8.19 ms
(graph replay alone 7.29), 16k 46.03-46.07 ms (replay 44.59).
Fix: `ovh_bench.py` wrote its MD npz to a hard-coded `logs/ovh/` -> FileNotFoundError at the end in integ; added
`os.makedirs("logs/ovh", exist_ok=True)` (line 205; results above were printed before the crash / rerun fine).

## Untested / open
* W=3 after the port (W=2 and W=4 run). Multi-GPU NVE / MD with repartitioning after the port.
* Skin list at 16k NVE and at >= 32k (only same-state 16k per-call bench); skin list + big's shared graph pool.
* 64k bitwise across processes (single run); 32k/64k vs FP32 reference (none exists at >= 32k).
* Stock (non-fused) UMAModel path after the port, except the `[stock]` case of test_uma_pbc_offsets (passed).
* det's `bench_det_ops.py` not re-run in integ. (Re-run OK in integ: `test_skin_nl.py` ALL OK (12 moves, 6 builds,
  symdiff 0; default xyz); `test_pack_chunk.py` 2k + 16k mixed: all chunk sizes valid, 16k chunk 1024 = 4606 tiles
  (-2 vs single-warp), pack 0.29 ms vs 2.20 ms (logs/port3/i_*.log).)
* Simulator-level MD (dynamis/) beyond the 30 Verlet steps of test_uma_fused_single_gpu (default and SKIN=0.5).

All GPUs idle at 17:15 UTC (only own PIDs were started; nothing killed). Scratch cold caches: the session scratchpad (ind_*, tri_*).
