# NOTES_BIG — single-GPU UMA crash at >= 32k atoms (big agent, 2026-11-25 15:39- UTC, job 238001)

Worktree `big` (copy of `integ`), GPU 2 only, no commits. Logs: `logs/big/` (r<N>_*.log in run order; refs `ref*.pt`,
dumps `d*_w1.npz`; originals of every edited file `logs/big/*.orig`; **`logs/big/big_fix.patch`** = `diff -u integ big`
of all library/benchmark edits, ready to port). Data: `DYNAMIS_DATA_DIR=/mnt/home/hqin1/data/uma_fused/ch4_mixed_eq`.

## TL;DR
Three independent problems, all fixed / worked around:
1. **Upstream fairchem 2.22 bug (all modes, stock eager + compiled)**: `fairchem/core/models/uma/triton/kernels.py`
   indexes per-edge rows with `edge_id = tl.program_id(0)` (int32) x row length. First overflow:
   `wigner_conv1_fused_bwd_kernel`, `gb = edge_id * 9 * C2` (grad_edge [E, 9, 256] = 2304/edge) -> int32 overflow at
   **E > 2^31/2304 = 932k edges** (~27k CH4/O2 atoms at 6 A) -> illegal address in the first backward (eager: surfaced
   in this Triton kernel with CUDA_LAUNCH_BLOCKING=1; without blocking it surfaces later, e.g. as the
   CUBLAS_STATUS_EXECUTION_FAILED / inductor-autotune errors NOTES_DATASET saw). Other rows in the same file:
   E*1536 (radial, > 1.40M edges), E*1152 (> 1.86M), E*81. **Fix (ours, runtime, no site-packages edit)**:
   `fairchem_patches.patch_fairchem_triton_int64()` loads a copy of kernels.py with
   `edge_id = tl.program_id(0).to(tl.int64)` (9 kernels; written once to `$TMPDIR/dynamis-<uid>/fairchem_kernels_i64/`)
   and rebinds the 9 kernel names in `triton/fused_wigner.py` + `triton/custom_ops.py` (the triton_op wrappers look
   them up as module globals at call time -> eager and torch.compile). Called in `UMAModel.__init__` (env
   `DYNAMIS_FAIRCHEM_I64=0` disables). Worth an upstream issue.
2. **Ours: CuTe K0r and K1 int32 row offsets** (fused path). `k0r_cute.py`: A row offset `ee * 2304` (and R
   `ee * 1536`) with `ee = tile*128 + ...` Int32 -> overflow at Ep > 932k (32k atoms: Ep ~1.15M) -> illegal address.
   `k1_cute.py`: ilv stores `mZ[(tile*144 + cg)*128 + lane]` (x8 halves) -> overflow at Ep > 1.86M (64k). Fix:
   `cutlass.Int64(tile)` in those index expressions (1 line in k0r, 2 in k1). Everything else in the fused fwd/bwd
   (K2, S1, S2 cuBLAS, S3 node_geo, glue, packing) ran clean at 64k (Ep ~2.36M) and gives uniform force errors over all
   atom-index ranges (no partial corruption).
3. **Memory (fused path)**: per-block CUDA-graph pools (4 fwd + 4 bwd graphs, each holding its own A [Ep,2304] / dA /
   dh transients) + the whole-call capture holding a second copy -> OOM at 64k. Fixes (ours, auto only for Ep > 1M, so
   2k/16k behaviour is unchanged): (a) `fused_block_v3._pool_for`: one CUDA-graph pool shared by all blocks' fwd/bwd
   graphs (captured in replay order; outputs stay referenced) + `empty_cache` after the warm-up
   (`DYNAMIS_UMA_SHARED_POOL=auto|1|0`); (b) `graphed_predict._recapture`: before the whole-call capture, drop the
   warm-up's inner per-block graphs (`fused_block_v3.release_inner_graphs`) and `empty_cache`
   (`DYNAMIS_UMA_BIG_CAPTURE=auto|1|0`). Fused 32k harness peak 153.6 -> 75.4 GB.
   Stock fairchem at 64k simply needs > 184 GB of activations (eager 32k peak 153.7 GB, compiled 102 GB): use
   `activation_checkpointing=True` (fairchem's chunked path; works, slow) or the fused path.

## Results (GPU 2, single runs)
| run | 32k (N 31968, E 1.088M) | 64k (N 64008, E 2.243M) |
|---|---|---|
| fairchem eager, no fix | illegal address (wigner_conv1_fused_bwd_kernel) | - |
| fairchem eager + i64 (`big_repro.py --i64`) | OK, 495 ms (Dynamis W=1), peak 153.7 GB | OOM (activations) |
| fairchem eager + i64 + activation ckpt | - | OK, 2508 ms, peak 33 GB (= 64k reference) |
| Dynamis stock compiled (`dist_bench --settings turbo`) | OK, **227 ms** | OOM (activations) |
| Dynamis stock compiled + AC (`--settings turbo_ac`) | - | inductor CantSplit compile error (not pursued) |
| Dynamis stock eager + AC (`--settings tf32eager_ac`) | - | OK, 2469 ms |
| fused harness (`big_fused.py`, cap mode, no whole graph) | 165 ms | 319 ms (steady peak 141.8 GB) |
| **Dynamis fused-graph W=1 (`dist_bench --fused --graph`)** | **97.4 ms** | **193.2 ms** |
(same harness at 16k: 52.9-53.7 ms -> 32k / 64k = 1.84x / 3.65x for 1.95x / 4.0x edges; fused-graph vs stock
compiled at 32k 2.33x; at 64k fused-graph is the only fast single-GPU option: 12.8x vs stock eager+AC.)

Accuracy (forces rel / max abs eV/A vs fairchem eager TF32; 64k vs eager + activation checkpointing):
| | 16k | 32k | 64k |
|---|---|---|---|
| fused harness | 1.49e-3 / 1.05e-2 | 1.50e-3 / 1.14e-2 | 1.48e-3 / 1.21e-2 |
| Dynamis fused-graph W=1 | | 1.51e-3 / 1.13e-2 | 1.50e-3 / 1.11e-2 |
| Dynamis stock eager / compiled W=1 | | 8.7e-4 / 8.9e-4 (rel) | eager+AC 6.6e-4 |
| Dynamis fused-graph vs Dynamis stock eager+AC | | | 1.48e-3 / 1.16e-2 |
64k per atom-index range (0-8k ... 56k-64k): 1.48e-3 .. 1.50e-3 (uniform -> no overflow-corrupted region).
Energies: diffs 0.4-7.8 eV at |E| = 3.3e7 / 6.6e7 eV = 1-2 fp32 ulps (fp32 ulp at 6.6e7 is 4 eV): the total energy
is fp32 in fairchem and Dynamis, so energy comparisons at >= 32k are at the fp32 resolution limit (rel 1e-8 - 1.2e-7).
Not done: 2 x 16k-per-GPU distributed comparison (rules: GPU 2 only); the eager(+AC) fairchem reference replaces it.
`big_fused.py` reports "bitwise reproducible False" also at 16k without any of these changes: the harness runs the
non-fused parts eagerly (fairchem eager scatter); not size related.

## Commands
```
source wt_env.sh; export DYNAMIS_DATA_DIR=/mnt/home/hqin1/data/uma_fused/ch4_mixed_eq
CUDA_LAUNCH_BLOCKING=1 python benchmarks/uma_fused/big_repro.py --system ch4_32k_mixed            # crash (no --i64)
python benchmarks/uma_fused/big_repro.py --system ch4_32k_mixed --i64 --save logs/big/ref32k_eager.pt
python benchmarks/uma_fused/big_repro.py --system ch4_64k_mixed --i64 --ac --save logs/big/ref64k_eager_ac.pt
python benchmarks/uma_fused/big_fused.py --system ch4_64k_mixed --iters 3 --ref logs/big/ref64k_eager_ac.pt
torchrun --nproc_per_node=1 benchmarks/uma_fused/dist_bench.py --system ch4_64k_mixed --fused --graph --iters 10 --dump d.npz
python benchmarks/uma_fused/big_mem.py ch4_16k_mixed fused     # per-module memory probe
```
`big_repro.py` / `big_fused.py` do the MOLE merge with `pred._lazy_init(cpu data)` instead of e2e_forces' warm-up
`pred.predict(cpu data)` (that runs a full stock eager predict on the GPU = the 153.7 GB peak at 32k, OOM at 64k).

## Changed files (all in big_fix.patch; originals in logs/big/*.orig)
* `dynamis_model/nnp/uma_fused/fairchem_patches.py`: + `patch_fairchem_triton_int64()` (appended).
* `dynamis_model/nnp/uma.py`: calls it in `UMAModel.__init__` before `get_predict_unit` (env DYNAMIS_FAIRCHEM_I64).
* `uma_fused/k0r_cute.py` (1 line), `uma_fused/k1_cute.py` (2 lines + comment): Int64 row offsets.
* `uma_fused/fused_block_v3.py`: `_pool_for` / `_SHARED_POOLS` (shared graph pool, auto Ep > 1M,
  `DYNAMIS_UMA_SHARED_POOL_MIN_EP`), `empty_cache` after the warm-up in `_capture` when shared,
  `release_inner_graphs(blocks)`.
* `uma_fused/graphed_predict.py`: release inner graphs + `empty_cache` before the whole-call capture (auto E > 1M).
* `benchmarks/uma_fused/dist_bench.py`: `--settings turbo_ac|tf32eager_ac`. New: `benchmarks/uma_fused/big_repro.py`,
  `big_fused.py`, `big_mem.py`.

## Regression (16k, Dynamis fused-graph W=1, gpu2.lock, 30 iters; `r25_regress16k.log`)
Int64 kernels 52.99 / 53.65 ms (two runs) vs original k0r/k1 52.92 ms -> no cost. Below 1M packed edges the
shared-pool / release paths are off (auto), so 2k/16k behaviour is unchanged. Forces new vs orig rel 6.2e-4, but
new vs new (separate processes) is also 5.9e-4: dist_bench W=1 fused-graph forces are NOT bitwise reproducible
process to process at 16k (pre-existing, independent of these edits; for the det agent / coordinator).

## Open
* Upstream: fairchem Triton kernels int32 offsets (any E > 932k on one device, e.g. 27k-atom molecular liquids).
