# NOTES_MERGE — radial-MLP fc3 fold (worktree `rad`) merged into int2

Merge agent, 2026-11-24 17:46-18:xx UTC. No commits. Pre-merge copies of every int2 file that was modified:
`int2/.pre_merge_rad_backup/` (fused_block_v3.py, fairchem_patches.py, node_geo_cu.py, fused_block_split.py,
e2e_forces.py). Restore = copy them back + delete the new files listed below.

## What was merged (details of the fold itself: NOTES_RAD.md, copied here)
Base check: rad's `.fused_block_v3_pre_rad_backup.py` == int2's `fused_block_v3.py` (byte-identical), i.e. rad
already contained the cap-geometry-cache fix; `glue_kernels.py` identical. rad's `fairchem_patches.py` /
`e2e_forces.py` are int2's versions + purely additive changes. => those 3 files were taken from rad as is.
Kern-side files (`node_geo_cu.py` optimised S3, `split_s1_cu.py`, `split_s1_mma*.py`, `fused_block_split.py` dh column
reorder) kept from int2 (rad had the old versions, no rad changes in them).

Package dir `dynamis_model/src/dynamis_model/nnp/uma_fused/`:
* new from rad: `fused_block_rad.py`, `k0_rad.py` (generated, experimental RAD_FWD=k0r), `.fused_block_v3_pre_rad_backup.py`
* from rad (modified files): `fused_block_v3.py` (two hooks `blk.radial_fill` / `blk.s3_rad` in `_fwd_cap` /
  `_bwd_split_raw`, no-ops for V3), `fairchem_patches.py` (`patch_unified_radial_hidden`)
* `node_geo_cu.py` (int2's optimised S3, cp.async prefetch + split mode): **new option `rad16`** —
  `_gen(rad16)`, `_lib(rad16)` (separate .so, cached as `_LIB16`), `node_geo_cu(..., rad16=False)`. rad16=True =
  rad's epilogue diff: drad `__half*`, FP16 store (uint2 of 2 x half2) at PACKED row `e` instead of fp32 at `orig[e]`,
  drad allocated [Ep, 1536] fp16. In the PF (cp.async) path the consumer block only had `eo`; rad16 adds
  `const long e = __shfl_sync(F, eA, k - kb);` there. With rad16=False the generated CUDA source is byte-identical
  to the pre-merge kernel (checked) -> non-fold path unchanged.
* `node_geo_cu_rad.py`: now a 3-line wrapper `node_geo_cu(..., rad16=True)` (was a copy of the OLD S3).
Benchmarks `benchmarks/uma_fused/`: `test_rad_fold.py`, `capture_radial_h.py`, `bench_k0_rad.py`, `gen_k0_rad.py` (new),
`e2e_forces.py` (RAD_FOLD=1). Root: `run_rad.sh` (paths -> int2), `run_merge_e2e.sh` (new, fold 1/0 back to back,
cap+epoch, iters 20, no flock), `NOTES_RAD.md`.

## Flags
* `RAD_FOLD=1` (env, e2e_forces.py): radial MLP stops at h, per block `FusedEdgeBlockRad(..., um.fc3_weight[i],
  um.fc3_bias[i], cuda_graph=...)`; requires `--path v3` and `--graph none|cap`.
* rad's knobs unchanged: `RAD_FWD=gemm|k0r` (default gemm), `RAD_SAVE_R=1|0`, `RAD_SPLIT=0|1` (1 for FP32 mode),
  `RG_BM/RG_BN/RG_NW`.
* e2e command: `source wt_env.sh; RAD_FOLD=1 DYNAMIS_DATA_DIR=/mnt/home/hqin1/git/Dynamis/experiments/exp_datasets/baselines
  timeout 900 python benchmarks/uma_fused/e2e_forces.py --compile --system ch4_16k_splited --graph cap --epoch --iters 20`
  (or `./run_merge_e2e.sh <tag> [systems]`).

## Verification
### unit: `test_rad_fold.py --capture $UMA_CAP2K --hcap /mnt/home/hqin1/data/uma_fused/uma_capture_2k_h --layer L` (logs/merge_test_rad_2k_layers.log)
| L | path | out | dx | dwigner | dwigner_inv | dh |
|---|---|---|---|---|---|---|
| 0 | fold | 3.21e-4 | 6.72e-4 | 4.63e-4 | 2.31e-3 | 6.75e-4 |
| 0 | v3+fp32 fc3 | 3.07e-4 | 6.41e-4 | 4.58e-4 | 2.02e-3 | 6.22e-4 |
| 1 | fold | 4.62e-4 | 7.09e-4 | 6.15e-4 | 1.25e-3 | 8.79e-4 |
| 1 | v3 | 4.39e-4 | 6.80e-4 | 6.16e-4 | 1.05e-3 | 8.31e-4 |
| 2 | fold | 5.63e-4 | 7.31e-4 | 6.92e-4 | 1.62e-3 | 7.93e-4 |
| 2 | v3 | 5.29e-4 | 7.12e-4 | 6.88e-4 | 1.43e-3 | 7.38e-4 |
| 3 | fold | 2.61e-4 | 6.50e-4 | 4.95e-4 | 1.25e-3 | 6.28e-4 |
| 3 | v3 | 2.54e-4 | 6.33e-4 | 4.88e-4 | 1.20e-3 | 5.85e-4 |
All 4 layers bitwise reproducible. `out` = NOTES_RAD E7 exactly; the backward errors are ~+3 % vs E7 for BOTH paths
(fold and v3) = the kern agent's S1-mma FP16-operand cost (NOTES_KERN: v3 dx 6.61 -> 6.80e-4); fold-minus-v3 gap
unchanged. Unit timing 2k L1 fold fwd+bwd 1.60 ms (rad worktree: 1.82).
### non-fold regression: `test_autograd_v3.py --capture $UMA_CAP2K --layer 1 --op` (logs/merge_v3_regress.log)
out 4.39e-4, dx 6.80e-4, dwigner 6.16e-4, dwigner_inv 1.05e-3, dradial 8.18e-4, reproducible, op == apply:
= NOTES_KERN line 88 exactly (unchanged by the merge).
### e2e uma-s-1p2 compiled TF32, `--graph cap --epoch --iters 20`, GPU 0, runs sequential (logs/merge_e1_fold{0,1}_*.log)
(pending)
