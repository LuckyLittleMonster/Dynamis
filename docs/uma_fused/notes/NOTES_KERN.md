# NOTES_KERN — latency/occupancy-bound kernels of the fused UMA-s edge block (S3, S1, K2)

kern agent, 2026-11-24 16:55-18:40 UTC, worktree `/mnt/home/hqin1/git/Dynamis-wt/kern`, GPU 1, no commits.
`source /mnt/home/hqin1/git/Dynamis-wt/kern/wt_env.sh` first. History: bwd `NOTES_BWD.md` R2-R3, fwd `NOTES_FWD.md` R2,
`NOTES_B.md` here (cap mode / device tile counts).

## Status (keep current) — 17:40 UTC (final for this session)
* **S3 (`node_geo_cu.py`)**, same signature `node_geo_cu(x, d, da, radial, csr, orig, num_out, r_layout)`:
  * `NGCU_PF=2` (default): cp.async software pipeline — per-warp SMEM ring of PF stages (4352 B/stage/warp); the next
    edge's da (9 rows) / radial (6 rows) / D row (+ the old dD values of the src pass) are copied while the current edge
    computes. `NGCU_CG=1` (default): 16 B `cp.async.cg` pieces (L2 only) + `__syncwarp`. Math unchanged -> outputs
    **bitwise identical** to the old kernel. 16k L1: **2.07 -> 1.556 ms**; 2k 0.394 -> 0.287.
  * `NGCU_SPLIT_N=4000`, `NGCU_SPLIT_NS=3` (defaults): if N <= 4000, every node's edge list is split over 3 warps,
    dx partials [2*3, N, 1152] (tgt parts, then src parts) summed in fixed order by `ngsum` (deterministic; dx not
    bitwise equal to the unsplit kernel: different fp32 association; errors identical to 3 digits). 2k: 0.287 -> 0.26.
    No effect at 16k (N > 4000; split would cost +0.05 there).
  * old kernel: `NGCU_PF=0` (or copy `node_geo_cu_kern_orig.py`). Copies: `node_geo_cu_best_1.56.py` (PF/CG, before
    split), `node_geo_cu_pre_split.py`.
* **S1**: the integration state (`fused_block_v3._bwd_split_raw`) called the round-2 `split_s1_cu.s1_cu` (2.24 ms at
  16k). Now `split_s1_cu.s1_cu` dispatches to the round-3 `split_s1_mma.s1_mma` (copied from the bwd worktree, +`cnt`
  device tile-count argument, same early-exit semantics as s1_cu) — env `S1_IMPL=mma` (default) / `cu` (old).
  `S1M_WEL=1` (default): Wt loads with an L2 evict_last policy (-0.02..0.035 ms).
  **Permuted dh (DHP) + next-row cp.async prefetch (CPR)**: dh columns permuted inside every 16-column block so
  each lane stores 8 B instead of 2 x 4 B, and the next z-row's zp / gate / first-run Wt words are copied into a
  per-warp SMEM double buffer by cp.async while the current row computes. S2 must then use row-permuted weights
  (`split_s1_mma.dh_perm_weights(W16)`); this is wired SAFELY: `FusedEdgeBlockSplit.__init__` (inherited by V3)
  permutes `self.W16` and sets `self.s1w.dh_perm = True`; `s1_mma` uses the permuted kernel only if that flag is set
  (env `S1M_DHP=auto` default; `0` = off everywhere; `1` = force, used by the stage harness which permutes W itself).
  CPR alone (no DHP) is neutral, so CPR follows DHP unless `S1M_CPR` is given. `S1M_CPR16=1` / `S1M_CPW16=1`
  (defaults): the zp / gate rows and the first-run Wt words are copied with ONE 16 B cp.async per lane each
  (+ `__syncwarp`, lanes read each other's pieces) instead of 4 B pieces.
  16k S1 incl. S0: **2.24 (round-2 cu) -> 1.82 (mma) -> 1.80 (WEL) -> 1.67 (DHP+CPR) -> 1.63 (16 B copies)**;
  2k S1 0.364 -> 0.33.
* **K2**: not touched (lowest priority; the fwd agent's R7-R24 A/Bs already cover ring depth, prefetch, hints, dinv layout).
* Library (`test_autograd_v3`, `host_bench_v3 --graph cap`, `logs/kern_lib_{old,new4}.log`): 16k L2 fwd+bwd
  **9.54 -> 8.31 ms** (backward ~5.4 -> ~4.2), 2k L1 **1.645 -> 1.43**; cap mode 16k **10.49 -> 9.46**, 2k **1.77 -> 1.56**;
  all bitwise reproducible, custom-op path == apply (2k L2 `--op`); accuracy = NOTES_BWD R3 (S1-mma's FP16 operands:
  2k L2 dx 7.12e-4 vs 6.93e-4 with the old cu S1, dwigner_inv 1.43e-3 vs 1.42e-3; DHP / split / PF change nothing at 3 digits).
* GPU 1 was occasionally disturbed by something else (two runs with 2k S3 at 0.35 / autograd 3.4 ms; re-runs normal):
  always compare with the in-process A/B tool.

## Wiring changes for the coordinator
* Kernel files with unchanged call signatures: `node_geo_cu.py`, `split_s1_cu.py` (S1_IMPL dispatch), `split_s1_mma.py`
  (new here; needs `split_s1.py`'s `s0_wt_lb`, present).
* **One wiring change, NOT in fused_block_v3.py**: `fused_block_split.py` `FusedEdgeBlockSplit.__init__` (5 lines after
  `self.W16 = ...`): permute `self.W16` with `split_s1_mma.dh_perm_weights` and set `self.s1w.dh_perm = True` when
  `S1_IMPL == "mma"` and `S1M_DHP != "0"`. If this hunk is not merged, s1_mma silently falls back to the logical dh
  order (correct, 0.13 ms slower at 16k). Anything that builds its own S2 weights from `w.W*` instead of `blk.W16`
  must use `dh_perm_weights` when `split_s1_mma.use_dh_perm(blk.s1w)`. Original copy: `fused_block_split_pre_kern.py`.
* Packaging note: S3 and S1 still build with nvcc at first use (.so cached in /tmp by source hash).

## Experiments
Timing tool: `benchmarks/uma_fused/bench_kern_stages.py` (new): all configs in one process, bitwise check vs cfg 0,
interleaved rounds, median of 5 x 20 launches; stage alone and S1+S2+S3. Single runs of `test_split_bwd.py` are
+-0.3 ms noisy on S3 (NOTES_BWD R2.9) — the A/B tool is not (max-min ~0.01 ms).

### S3 (16k layer 1, row-major radial, `TILE_LOCAL=1 python benchmarks/uma_fused/bench_kern_stages.py --capture $UMA_CAP16K --stage s3 --cfg ...`)
| # | variant | regs | S3 median ms | S1+S2+S3 | bitwise == old | notes |
|---|---|---|---|---|---|---|
| k0 | old (PF=0) | 162 | 2.070 | 4.905 | - | |
| k1 | PF=2, 8 B cp.async.ca per lane (lane reads only its own bytes, no sync) | 168 | 1.559 | 4.421 | yes | 12 warps/SM, 35 KB SMEM/block |
| k2 | PF=3 | 168 | 1.564 | 4.416 | yes | |
| k3 | PF=2 CG=1 (16 B cp.async.cg, syncwarp) | | **1.556** | **4.405** | yes | |
| k4 | PF=3 CG=1 | | 1.563 | 4.418 | yes | |
| k5 | PF=4 CG=1 | | 1.569 | 4.454 | yes | |
| k6 | PF=3/2 + MINB=4 (128 regs) | 128 | 2.17 / 1.78 (single runs) | | | worse (spills) |
| k7 | PF=2 + `NGCU_DLDS=1` (D by broadcast LDS from the staged row instead of 35 shuffles) | | 1.554 (2k 0.285 vs 0.288) | | yes | no gain -> S3 not shuffle/issue bound at 16k |
| k8 | `NGCU_WPB=2` (2 warps/block) / WPB 2 MINB 7 (14 warps, 128 regs + spill) / WPB 1 MINB 13-14 | 167 / 128 | 1.556 / 1.615 / 1.61-1.62 (2k 0.288 / 0.329 / 0.31) | | | no gain; default WPB 4 |
| k9 | PF depth at 2k: 0 / 2 / 3 / 4 / 6 | | 2k 0.393 / 0.290 / 0.288 / 0.293 / 0.282 | | | depth-insensitive |
Per pass (16k, `NGCU_SIDES=1|2`): tgt 0.974 -> 0.777, src 1.124 -> 0.810 (src gained more: the dD read-modify-write is now
prefetched too). Each pass moves ~4.4 GB incl. ~2 GB of fp32 drad / dD writes -> ~5.6 TB/s mixed; the write stream alone
at the measured ~3.8 TB/s is ~0.5 ms per pass => S3 is now close to its practical bandwidth floor (~1.3-1.4 ms).
2k S3 (0.29 ms, 2000 nodes = 1.1 waves of 12 warps/SM) is wave-quantisation / per-warp-chain bound: splitting long
edge lists over 2 warps with a fixed-order dx partial sum would be the next step for small partitions.

| k10 | **split mode** (N <= NGCU_SPLIT_N: each node's edges over NS warps, fixed-order partial sum) 2k NS 2 / 3 / 4 / 6 | | 2k 0.264 / **0.259** / 0.267 / 0.282 (vs 0.285) | | no (association), repro | 16k NS 2: 1.662 vs 1.607 -> only for small N |
Split-mode verification (`logs/kern_verify_split.log`, `logs/kern_lib_split2k.log`): 2k L0-L3 errors identical to the
table below (3 digits), reproducible; cap mode 2k: == eager except dDinv 7.6e-9 (as before), perturbed graph
E 79740 -> 78173 first call 3.9 ms, then 2.8 ms; autograd 2k 1.51 ms (split) vs 1.53 (no split).

2k (test_split_bwd, L1, vs fp64): errors unchanged (dx 6.29e-4, dD 5.81e-4, dDinv 6.34e-4, dradial 7.35e-4), repro;
S3 0.396 -> 0.290 (PF=2), ilv radial also verified for CG=1.
Bytes: ~8.4 GB per S3 (both passes) -> 1.56 ms = 5.4 TB/s (floor ~1.3 ms).

### Library step (before S1 tweaks: S3 PF=2 CG=1 + S1_IMPL=mma vs old = `NGCU_PF=0 S1_IMPL=cu`), `./run_kern_lib.sh new|old` -> `logs/kern_lib_{new,old}.log`
| case | old | new | accuracy / checks |
|---|---|---|---|
| autograd v3 2k L1 fwd+bwd (eager) | 1.645 | **1.50** | new: out 4.39e-4, dx 6.80e-4, dwigner 6.16e-4, dwigner_inv 1.05e-3, dradial 8.18e-4 (old: 6.61e-4 / 5.90e-4 / 1.03e-3 / 8.12e-4: the S1-mma FP16-operand cost documented in NOTES_BWD R3); reproducible |
| autograd v3 16k L2 fwd+bwd (eager) | 9.54 | **8.46** | reproducible |
| host_bench cap 2k wall fwd+bwd | 1.771 | **1.617** | repro; == eager except dDinv 7.6e-9 rel (S0 cuBLAS at N_cap, as NOTES_B) |
| host_bench cap 16k wall fwd+bwd | 10.49 | **9.50** | bitwise == eager, repro |

### S1 (16k layer 1, `bench_kern_stages.py --stage s1`, all bitwise == default after un-permuting dh)
| # | variant | regs / spill | S1 median ms (incl. S0) | notes |
|---|---|---|---|---|
| s0 | default (BT 128, MINB 2) | 128 / 0 | 1.825-1.831 | |
| s1 | BT 64 `S1M_MAXREG=112` (18 warps/SM) | 112 / 8 B | 1.948 | more warps does NOT help |
| s2 | BT 32 MAXREG 104 (19 warps) | 104 / 16 B | 1.980 | |
| s3 | BT 96 NBLK 6 (21 warps) | 96 / 196 B | 2.106 | |
| s4 | BT 128 NBLK 5 (20 warps) | 96 / 224 B | 2.038 | |
| s5 | BT 64 MAXREG 96 | 96 | 2.055 | |
| s6 | `S1M_STCS=0` (plain dh stores) | | 1.894 | .cs stores better |
| s7 | **`S1M_DHP=1`**: dh columns permuted per 16-block so each lane stores 8 B (4 halves) instead of 2 x 4 B | | **1.772** | needs S2 with permuted W rows (wiring, see below) |
| s8 | DHP + `S1M_DEF=1` (dinv coef loads evict_first, L1 no_allocate) | | 1.816 | worse |
| s9 | **`S1M_WEL=1`** (Wt loads with L2 evict_last policy) | | **1.808** (alone), **1.745-1.748** with DHP | now DEFAULT |
| s10 | `S1M_QU=2` (q loop unrolled x2) / + MINB 0 | | 1.888 / 2.181 | worse |
| s12 | **DHP + `S1M_CPR=1`** (next row's zp / g / first-run Wt words -> SMEM double buffer by 4 B cp.async, 3 KB/warp) | 128 / 8 B | **1.672** (DHP alone 1.740-1.755, CPR alone 1.835-1.865) | default via the wrapper flag; 2k 0.336 vs 0.364 |
| s13 | DHP + `S1M_CPR=2` (2 rows ahead, 3 buffers) | | 1.701 | no better |
| s14 | DHP + CPR + **`S1M_CPR16=1`** (zp / gate row = one 16 B cp.async.cg per lane, `__syncwarp`) | | 1.648 (vs 1.689 same run) | default; 2k 0.325 |
| s15 | + **`S1M_CPW16=1`** (first-run Wt words = one 16 B cp.async per lane; per-lane pair bases wbL/wsL) | 128 / 8 B | **1.631** (vs 1.659 same run) | default; 2k 0.347 vs 0.350 (noise); copy `split_s1_mma_kern_best_1.63.py` |
| s11 | `S1M_ZOFF=1`: kernel writes the 46 off-block zeros, dDinv `torch.empty` (no 188 MB memset) | | 1.854 (vs 1.809) | worse: scattered 4 B zero stores cost more than the memset |
CPR16+CPW16 verification (`logs/kern_verify_cpw16.log`, `S1M_DHP=1` harness): 2k L0-L3 and 16k --max-edges 200000 errors
identical to the table below, reproducible, total 2k 0.735-0.739 ms (was 0.81 at session start with S1-mma, 0.88 with cu).
DHP+CPR stage verification (`logs/kern_verify_dhp_cpr.log`): 2k L0-L3 + 16k --max-edges 200000 errors identical to the
table below (3 digits), reproducible; 16k full: S1 1.668 | S2 1.053 | S3 1.658 (disturbed? A/B says 1.56) | total 4.35.
DHP end-to-end (stage harness with `dh_perm_weights(W16)` for S2, `S1M_DHP=1`): 2k L1 errors identical
(dx 6.29e-4, dD 5.81e-4, dDinv 6.34e-4, dradial 7.35e-4), reproducible. S1 remains latency bound per warp
(more warps via fewer registers is slower, deeper unroll spills); the ~0.65 ms skeleton of NOTES_BWD R3 stands.

### Final stage verification (defaults S1 mma+WEL, S3 PF=2 CG=1; `./run_kern_verify.sh` -> `logs/kern_verify.log`)
| case | dx | dD | dDinv | dradial | repro |
|---|---|---|---|---|---|
| 2k L0 (ilv 0 / 1) | 5.98e-4 | 4.38e-4 | 1.06e-3 | 6.11e-4 | yes |
| 2k L1 | 6.29e-4 | 5.81e-4 | 6.34e-4 | 7.35e-4 | yes |
| 2k L2 | 6.12e-4 | 5.72e-4 | 8.41e-4 | 6.26e-4 | yes |
| 2k L3 | 5.87e-4 | 4.55e-4 | 7.53e-4 | 5.51e-4 | yes |
| 16k L1 --max-edges 200000 | 6.32e-4 | 5.70e-4 | 6.36e-4 | 7.27e-4 | yes |
= exactly the NOTES_BWD R3 numbers of S1-mma (S3 is bitwise unchanged; WEL is a cache hint only). Both radial layouts.
Timings in that log are disturbed (S3 0.35 at 2k; re-run alone: 0.288 | total 0.809 ms at 2k; 16k total 4.40 ms).


## Files (all untracked, kern worktree)
* `dynamis_model/src/dynamis_model/nnp/uma_fused/node_geo_cu.py` — S3 (knobs NGCU_PF / CG / SPLIT_N / SPLIT_NS / WPB / DLDS /
  MINB / SIDES / FF2). Copies: `node_geo_cu_kern_orig.py` (as received), `node_geo_cu_best_1.56.py`, `node_geo_cu_pre_split.py`,
  `node_geo_cu_best_split.py` (= current).
* `.../split_s1_mma.py` — S1 mma (from bwd R3) + `cnt`, knobs S1M_WEL (default 1), S1M_DHP (auto), S1M_CPR (= DHP),
  STCS, DEF, ZOFF, QU, MAXREG, NBLK (default off), helpers `dh_perm_index()`, `dh_perm_weights(W16)`, `use_dh_perm(s1w)`.
  Copies `split_s1_mma_kern_best_1.80.py` (WEL), `split_s1_mma_pre_cpr.py`, `split_s1_mma_kern_best_1.67.py` (DHP+CPR),
  `split_s1_mma_kern_best_1.65.py` (+CPR16), `split_s1_mma_kern_best_1.63.py` (= current);
  bwd's `split_s1_mma_best_1.82.py` and `node_geo_cu_ef.py` copied for reference.
* `.../split_s1_cu.py` — `S1_IMPL` dispatch (default mma).
* `.../fused_block_split.py` — DHP wiring in `FusedEdgeBlockSplit.__init__` (copy of the original: `fused_block_split_pre_kern.py`).
* `benchmarks/uma_fused/bench_kern_stages.py` (new A/B tool), `test_split_bwd.py` (= bwd's version with `--s1 mma`,
  `--s3 7`, + `S1M_DHP=1` -> permuted S2 weights; old copy `test_split_bwd_pre_kern.py`).
* `run_kern_lib.sh new|old` (library checks), `run_kern_verify.sh` (stage verification). Logs `logs/kern_*.log`.

## Commands (after `source /mnt/home/hqin1/git/Dynamis-wt/kern/wt_env.sh`)
* stage correctness: `TILE_LOCAL=1 [R_ILV=1] timeout 600 python benchmarks/uma_fused/test_split_bwd.py --capture $UMA_CAP2K --layer L --s1 mma --s3 5 [--no-ref] [--max-edges 200000]`
* A/B timing: `TILE_LOCAL=1 timeout 1200 python benchmarks/uma_fused/bench_kern_stages.py --capture $UMA_CAP16K --stage s3|s1 --cfg "ENV=.." --cfg ..`
* library: `./run_kern_lib.sh new` (old kernels: `./run_kern_lib.sh old` = `NGCU_PF=0 S1_IMPL=cu`).

## Dead ends / not worth it (this session)
* S1 with more warps (fewer registers via __maxnreg__ / launch bounds): always slower (s1-s5). S1 q-loop unroll: slower.
* S1 in-kernel off-block zeros instead of the dDinv memset: slower. S1 evict_first on dinv coef loads: slower.
* S3 deeper pipelines (PF 3-6), D via broadcast LDS, smaller blocks / 14 warps: no gain -> S3 at 16k is at its
  bandwidth limit (~5.6 TB/s mixed read/write, ~2 GB of fp32 writes per pass).

## Next steps (for a successor)
1. S2+S3 fusion (da never in HBM, NOTES_BWD R2.7 item 3) is now the largest S3-side lever (~0.6-0.8 ms at 16k).
2. S1 (1.63): the per-warp latency chain (Wt LDG -> movmatrix -> mma -> epilogue) at 16 warps/SM; options: stage Wt
   fragments of the next row in SMEM by cp.async (zp/g staging alone did not help, NOTES_BWD m7), ldmatrix for zp/g.
3. Small partitions: S3 tgt + src passes in ONE launch in split mode (src writes a second dD buffer, fixed-order add)
   to remove the inter-pass tail (~0.03 ms / layer at 2k).
4. `cudaFuncSetAttribute` is done once per .so (static flag) — fine for one GPU per process; per-device if several
   GPUs share a process.
