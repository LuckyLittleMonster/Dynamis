# NOTES_SLIM — slimming the fused UMA-s code to the default path (REVIEW_PR9)

Worktree `/mnt/home/hqin1/git/Dynamis-wt/slim` (copy of integ incl. FP64 energy head + persistent compile cache).
No commits. `source wt_env.sh` (4 GPUs). Logs, scripts, dumps: `logs/slim/`.
Session 1: job ends 21:50 UTC 2026-11-25 (runs stop 21:38).

## Golden numbers (CURRENT code, before any refactor) — dist_bench W=1 fused graph, ch4_mixed_eq
Command: `logs/slim/golden.sh <tag> <gpu> <2k|16k>` (= `dist_bench.py --system ch4_<k>_mixed --fused --graph
--exchanger default --iters 20 --warmup 3 --clean-exit --dump logs/slim/<tag>_<k>.npz`, DYNAMIS_DATA_DIR=ch4_mixed_eq).
Compare: `python logs/slim/cmp.py new.npz logs/slim/base_<k>.npz` (bitwise flags + rel diff + checksums).
| | energy (eV) | sum abs F | sum F.i | ms/call median (base / base2) |
|---|---|---|---|---|
| 2k (E 69092) | -2060640.770379 | 3547.107011 | 3.780075e+04 | 13.22 / 12.59 |
| 16k (E 557738) | -16503706.629719 | 28523.632730 | -4.114652e+05 | 51.35 / 50.53 |
base vs base2 (two fresh processes, shared inductor cache ~/.cache/dynamis/inductor): **bitwise identical** (2k and 16k).

## New pytest (dynamis_model/tests/uma_fused/), all synthetic or repo data; skip without sm_100
* `test_uma_fused_edge_block.py` (4 tests): FusedEdgeBlockRad cap mode `.op` fwd+bwd vs fp64 autograd of
  `reference.edge_block_reference` (synthetic SO(2)-structured weights, random block-diagonal orthogonal D,
  Dinv = env * D^T, radial = h W_last^T + b): rel err out 6.3e-4, dx 7.3e-4, dD 7.4e-4, dDinv 7.4e-4, dh 7.1e-4
  (tol 2-3e-3; dD/dDinv compared on block-diagonal entries, off-block must be exactly 0); zero rows for non-targets;
  bitwise repeat; neighbour-list change within capacity (epoch via new_topology + identity path), no re-allocation;
  capacity growth (E > E_cap, N > N_cap -> gen+1); degree > 128 -> ValueError from the lazy check.
* `test_uma_fused_small_kernels.py` (6): wigner_l2 vs fairchem einsum fp64 (fwd max abs < 2e-6, grad), orthogonality,
  bitwise; EDE vs fairchem formula fp64 (fwd + 3 grads < 1e-5), bitwise; gpu_pack validity (3 random graphs, every edge
  once, whole segments, <= 7 slots, padding tail), overflow + bad-degree flags.
* `test_uma_fused_model.py` (1): UMAModel fused graph vs stock on ch4_2k_splited (DYNAMIS_DATA_DIR, default
  experiments/exp_datasets/baselines — the slim worktree has no xyz: use
  `DYNAMIS_DATA_DIR=/mnt/home/hqin1/git/Dynamis/experiments/exp_datasets/baselines`), 3 configs with changing
  neighbour list, bitwise repeat per config, config 0 reproduced bitwise after the re-packs.
Status on the CURRENT code: see "Runs" below.

## Runs
| time | what | result |
|---|---|---|
| 20:15 | golden base / base2 2k + 16k | bitwise equal, table above |
| 20:2x | small kernels | 6 passed |
| 20:20 | edge-block tests on CURRENT code (FusedEdgeBlockRad cap) | 4 passed |
| 20:21 | model test on CURRENT code | 1 passed (214 s) |
| 20:22 | NEW `edge_block.FusedEdgeBlock` vs old `FusedEdgeBlockRad`: op fwd+bwd on 4 graphs (list change, capacity growth) `logs/slim/opdump.py` | **bitwise identical** (all 5 outputs x 4 graphs) |
| 20:23 | tests on edge_block (`logs/slim/tests.sh eb 2 3`) | kernels 10 passed; model 2 passed (new + test_uma_fused_single_gpu) |
| 20:23 | golden eb 2k/16k | 16k bitwise = base (51.83 ms); 2k forces differ 2.5e-4 (energy bitwise) -> see "2k cache pollution" |
| 20:24 | nvcc_build (common.py) wired into gpu_pack / node_geo_cu / split_s1_mma; `logs/slim/sass_cmp.py` | SASS of all 3 libs identical to the old per-module builds |
| 20:24 | K1 / K0r compile cache -> common.KERNELS (K1 compiled once, not per block); fp16_patches global cuBLAS flags moved into apply_all (+ docstring); gpu_pack SMEM_SEGS cap only on the single-CTA path | - |
| 20:25 | 63 superseded files moved to `_archive_staging/dynamis_model/src/dynamis_model/nnp/uma_fused/` (incl. DESIGN.md, all *_best_*, fused_block*, k0_*, k1_conv1, glue, node_bwd, split_s1_cu, cute_block_fwd, node_geo_cu_rad, reference_bwd) | package = 17 files |
| 20:27 | golden 2k x4 in parallel (GPUs 0-3, r0..r3) on current code | all 4 **bitwise = base** (12.37-13.10 ms) |
| 20:29 | golden 16k (s1) on current code | **bitwise = base**, 50.09 ms |

### 2k "alternative state" — PRE-EXISTING run-to-run nondeterminism (open finding for the det / cache PR)
Some 2k processes give ONE discrete alternative result: forces 2.484e-4 rel / max 1.959e-3 vs base (every atom
differs, median 6.6e-5 eV/A), energy bitwise equal (backward only); the alternative is itself bitwise reproducible
(eb == eb2 == t3 == t4 == fin == ...). OLD code (integ worktree, `logs/slim/golden_old.sh`): 3 of 10 processes
(old5, old7, isoold2); new code: 6 of ~20. Happens on every GPU, with or without other load (isoold2 + iso2 ran
alone, sequentially, on GPU 0). 16k: never (13/13 bitwise). Not the inductor cache (no writes in those runs; the
pytests use their own cache dir); no runtime Triton autotuner in fairchem / dynamis_model. The op itself is bitwise
(edge_block vs old FusedEdgeBlockRad, `logs/slim/op_old.pt`). => a per-process binary choice in the backward of the
whole model at 2k, pre-existing; NOTES_DET / NOTES_HEADCACHE's "bitwise across processes" claim does not hold at
2k. Ruled out: K1 `num_ctas` (`get_max_active_clusters(2)` = 76 in 6 concurrent processes on all GPUs, 21:12).
Candidates: cuBLASLt heuristic choice for an FP16 / TF32 backward GEMM, inductor runtime (e.g. a kernel launched with a size-hint-dependent
config). Next: dump per-layer backward outputs (dx of each edge op, node-FFN grads) in an alt vs base process to
localise; CUBLASLT_LOG_LEVEL=2; print K1 num_ctas per process.
Lesson: CuTe DSL re-reads the kernel source file at compile time, and modules are imported lazily: never edit
library files while any run is in flight (n1 crashed with "Failed to parse function k1c_host", t2's model test with
a `rad16` TypeError — both self-inflicted, not regressions).

## Line counts (library .py; PR #9 scope = 26 kernel/host files)
| area | before (PR #9 stack) | session 1 end | session 2 end (final) |
|---|---|---|---|
| kernel + host files (PR #9 scope) | 8,144 (26 files) | 4,482 (11 files, k2c 1,538) | **3,484** (11 files: common 103, reference 143, ede 149, gpu_pack 251, wigner 302, k0r 296, k1 346, k2 588, s1_mma 456, node_geo_cu 251, edge_block 399) |
| integration (dynamis_fused, fairchem_patches, fp16_patches, graphed_predict) | 1,329 | 1,040 | 1,040 (393 + 153 + 151 + 343) |
| docs | DESIGN.md 767 + lab notes | README 124 | README 147 (+ file table) |
| pytest | 0 | 399 (3 files, 11 tests) | 399 + existing test_uma_fused_single_gpu 83 |
| benchmarks/uma_fused | 92 scripts | 92 | 28 scripts (3,116 lines), all import (`logs/slim/bench_import_exec.py`); 65 archived |
| package dir | 93 files, 41k lines | 17 files | 17 files (k2c -> k2_cute.py) |

## Session 2 (job ends 23:36 UTC 2026-11-25; agent started 21:38) — steps 1-4 of the session-1 "next" list

### What changed (all verified, see Runs 2)
1. **K2c -> `k2_cute.py` (1,538 -> 588 lines)**, written fresh from the default path of `cute_block_fwd_k2c.py`
   (old file archived verbatim in `_archive_staging/.../uma_fused/`): dropped the producer / conv1 helpers (kept the
   empty conv1 handshake as `z_ready`: `acc_prod.acquire_and_advance().commit()`), K2B_PAIR/QDB/ZR/RW/RPROBE/CPF/
   IDLE_LATE/PADSMEM/DYNKV=2, K2C_DBG/NOCOEF, K2W_DBG/QB=0/RED!=1/Y, AB=2, NEPI=1 / 512-thread arms, K2T_* probes, every
   unused constant / pipeline (a0, a1, zr, qq, qb) / mbarrier / TMA partition / fragment / `c.` field, the `probe` and
   `save_act` Constexprs, the runtime `if dbg:` clock stamps (MMA warp + epilogue WG0) and `mDbg`. Kept exactly:
   setmaxnreg 176 / 152 / entry 168 (+ assert), `min_blocks_per_mp=1`, sW (64 KB V ring via the 512 x W_KB layout),
   sZ 1024 alignment, allocation order sW, sZ, sB3, sA3, sBias, sDv; the SharedStorage struct shrank 340 -> 260 B,
   both round up to 384 B, so every SMEM buffer keeps its offset. Host: `k2_host(v1, v2, v0, b0, c0, dinv, slot,
   tile_nodes, node_out, cnt, save_z, save_g, num_ctas, stream)` (6 TMA descriptors + x16/src/tgt/d/r/dbg/save_v gone)
   + launch wrapper `k2_cute(...)` (compile cache `common.KERNELS`, like k0r_cute). edge_block: `pack2`, `pad_rows`,
   `_m1/_m2_col_perm`, wg/w1/w2/ws, `_dbg`, `_dummy_v`, `_k2` removed (-51 lines).
2. `common.py`: + `CP_EVICT_FIRST/LAST`, `set_regs(n, entry)` (used by k0r, k2). **k0r**: PB/PUNROLL list plumbing
   collapsed, `save_r` Constexpr removed (R always written; compile key loses `save`), duplicate `cuda` import,
   local set_regs / CP_EVICT. **k1**: the `do_a` / `do_w` runtime branches of the single TMA warp (TMAW_WARP ==
   TMA_WARP) removed, docstring (no k1_conv1 reference), CP_EVICT from common. **gpu_pack**: single-CTA `greedy` +
   `pack_launch` + next-fit (window < 0) + `SMEM_SEGS` cap + `DYNAMIS_UMA_PACK_CHUNK` env removed (PACK_CHUNK = 1024
   constant; env now in `dynamis_fused._RETIRED_ENV`). **s1_mma** generator: all `S1M_*` preprocessor arms resolved
   (DEF 0, WEL 1, ZPOL 0, WPOL 0, STCS 1, EF 1, ABL 0), unused helpers (cpz4, cpw4, lds32, sts32, cpa_issue), POL_EF,
   dead locals (zb_/gb_/wb_, zq_b/gq_b, zgp/ggp, bb, cpb, h, lead3, gq for row 0) -> generated source compiles with 0
   warnings (was 25). **node_geo_cu**: `R_L` template parameter + `r_layout` launch argument (always 0), `ld_h4`, `DR`.
3. benchmarks/uma_fused: 65 scripts archived to `_archive_staging/benchmarks/uma_fused/` (k1_triton*, _k0_gen*,
   probe_*, test_block_fwd*/test_bwd_*/test_autograd*/test_split_bwd/test_rad_fold/test_k1c/test_gpu_pack/
   test_pack_chunk/test_reference_bwd/test_cute_*, e2e_forces, e2e_graph, profile_e2e_components (+ run_/summarize_),
   host_bench_v3, npad_seq, prof_k0r_fwd, bench_k0_rad, bench_k0r_cute, bench_kern_stages, check_bwd_fused_math,
   make_fp32_ref, gen_k0_rad, wip/, tools/). Ported: dynamis_md.cap_stats -> `edge_block._CAP`; ovh_bench --cmp-old
   no longer toggles PACK_CHUNK; make_ref_mixed has its own `load` (was e2e_forces.load). 28 remaining scripts:
   `logs/slim/bench_import_exec.py` executes every import statement of each (incl. nested) + hasattr of module-alias
   attributes -> 28 ok, 0 failed. (`logs/slim/bench_imports.py`: static check, 0 broken.)
4. docs/uma_fused/README.md: K2 row, PACK_CHUNK row removed, 2k alternative-result caveat in §5, timings, §9 file
   table with line counts.

### Runs 2
| time | what | result |
|---|---|---|
| 21:40 | `opdump.py new` on session-1 code -> `op_prek2.pt` | bitwise = op_new.pt = op_old.pt |
| 21:42 | op dump after K2 rewrite (`op_k2a.pt`) | **bitwise = op_prek2** (4 graphs x 5 outputs) |
| 21:43 | tests k2a (`t_k2a_*`) | kernels 10 passed; model 2 passed |
| 21:44 | golden k2a 16k | **bitwise = base**, 50.11 ms |
| 21:46 | SASS (cuobjdump, per function, names ignored; `logs/slim/stage/sasscmp.py`) old vs new generated source | gpu_pack: seg_scatter / greedy_chunk / tiles_gather / fill identical; S3: ngk<0,false> / ngk<1,true> / ngsum identical to the R_L=0 instances; S1 s1m identical (also after the dead-local cleanup) |
| 21:47 | op dump after k0r / k1 / gpu_pack / s1 / node_geo (`op_st2.pt`) | **bitwise = op_prek2** |
| 21:47 | tests st2 | kernels 10 passed; model 2 passed |
| 21:49 | golden st2 16k | **bitwise = base**, 50.48 ms |
| 21:51 | K2 alone, old (archived k2c, compiled from `_archive_staging`) vs new, same process, 16k-like graph (E 561k, 4,877 tiles), `logs/slim/k2_time.py` | node_out old == new bitwise; 3 processes: old 0.978 / 0.980 / 0.996 ms, new 0.994 / 0.991 / 0.994 ms -> equal within the process-to-process spread (no gain from removing the stamps) |
| 22:00 | final round fin2 (after the last library edit: `_RETIRED_ENV`), `t_fin2_*`, `fin2_{16k,2k}` | kernels 10 passed; model 2 passed; golden 16k **bitwise = base** 50.28 ms; golden 2k **bitwise = base** 12.07 ms (this process in the base state) |

### Session-2 state / remaining
Steps 1-4 of the assignment done; library = final state above (no edits after 22:00). Backups of every file edited in
session 2: `logs/slim/pre_k2c/` (k2c, edge_block, k0r, k1, gpu_pack, s1_mma, node_geo_cu, common before session 2);
staged versions + SASS dumps: `logs/slim/stage/`. Remaining (not done):
* 9b / 9c have no dedicated kernel tests (REVIEW §4.3 `test_fwd_kernels.py` / `test_bwd_kernels.py`); today they are
  only covered through the op test of 9d (`test_uma_fused_edge_block.py`) and `logs/slim/k2_time.py` (K2 old vs new).
* graphed_predict: `pad_edges` ghost-atom arguments (lo / max_per_ghost) and the `_body` override (session-1 item 4).
* k1_cute `K1.__call__(cnt=None)` fallback (unused by edge_block), `common.W_KB` only sizes K2's V ring.
* 2k alternative-result nondeterminism (pre-existing, see above): investigated separately.


## PR split (REVIEW_PR9 §4.3) — files + lines as of session-2 end, ready to cut from this tree
Each PR is importable on its own (imports only point downwards). Kernel tests skip without sm_100. Lines = `wc -l`.
| PR | files | lines |
|---|---|---:|
| **9a** foundations | `dynamis_model/src/dynamis_model/nnp/uma_fused/__init__.py` (0), `common.py` 103, `reference.py` 143, `gpu_pack.py` 251, `ede_fused.py` 149, `wigner_l2.py` 302; `docs/uma_fused/README.md` 147 (whole README: it describes the final state; or a skeleton + §1-2 here and the rest with 9d); `dynamis_model/tests/uma_fused/test_uma_fused_small_kernels.py` 132; `benchmarks/uma_fused/gen_wigner_l2_kernels.py` 33 | 948 lib + 147 doc + 132 test + 33 tool = **1,260** |
| **9b** forward kernels | `k0r_cute.py` 296, `k1_cute.py` 346, `k2_cute.py` 588 (need common) | **1,230** (no dedicated test yet: covered by 9d's op test; REVIEW wants `test_fwd_kernels.py`) |
| **9c** backward kernels | `s1_mma.py` 456, `node_geo_cu.py` 251 (need common.nvcc_build + reference tables) | **707** (no dedicated test yet: covered by 9d) |
| **9d** edge block | `edge_block.py` 399 + `dynamis_model/tests/uma_fused/test_uma_fused_edge_block.py` 185 | **584** (9c+9d merge well: 1,291) |
| **then** integration | `dynamis_fused.py` 393, `fairchem_patches.py` 153, `fp16_patches.py` 151, `graphed_predict.py` 343, `nnp/det_ops.py` 86, `compile_cache.py`, the fused hunks of `nnp/uma.py`; tests `dynamis_model/tests/uma_fused/test_uma_fused_model.py` 82, `dynamis_model/tests/test_uma_fused_single_gpu.py` 83 (+ `test_uma_pbc_offsets.py` fused case) | 1,126 lib + 165 test + uma.py hunks |
| (benchmarks) | `benchmarks/uma_fused/` 28 scripts, 3,116 lines (dist_bench*, dist_md, dynamis_md, ovh_bench, big_*, det/, validate/, capture_*, make_ref_mixed, cmp_ref_mixed, precision_check, test_ede_fused, test_skin_nl, test_padded_exchanger, dist_capture_test, trace_busy, bench_baseline); need `benchmarks/profile_uma_breakdown.py` | separate PR or with the integration |
Not in any PR: `_archive_staging/` (63+ library files incl. `cute_block_fwd_k2c.py`, 65 benchmark scripts) -> `archive/uma-fused-explorations`
branch verbatim, with the NOTES_* lab notes and DESIGN.md.
Totals: kernel + host library 3,484 (9a-9d), integration 1,126, tests 399 + 83, docs 147.

## Done / next (session 1 text, superseded by "Session 2" above)
Done (session 1, 20:12-21:00 UTC): steps 1, 2, 4, 5 complete; step 3 partly: host chain -> edge_block.py; S1 merged +
generator specialised; S3 generator specialised; k1 / k0r knobs and probe arms removed; fp16_patches / fairchem_patches
variants removed; graphed_predict atom padding removed; sm_100 check + retired-switch warning in enable_fused,
print -> logging. REMAINING of step 3: K2c (the big one), the IR-changing k0r/k1 cleanups, gpu_pack single-CTA path.
Current state verified at t6 (all edits incl. graphed_predict): goldens 2k (x2) + 16k **bitwise = base**; kernel
tests 10 passed; model tests 2 passed. Final clean timing runs "fin" (16k GPU 0, 2k GPU 1) + skin-list check
(DYNAMIS_UMA_SKIN=0.5 test_uma_fused_single_gpu): see the Runs table / logs/slim/fin_*.log, t_skin.log.
Backups of every edited file before its edit: logs/slim/pre_nvcc/ (originals of edited files; untouched originals
of everything else are in _archive_staging/ or identical in the integ worktree).
Verification rule used: generated CUDA byte-identical (gen_dump) or SASS identical (sass_cmp); op dump bitwise vs
`logs/slim/op_old.pt` (old FusedEdgeBlockRad, 4 graphs incl. list change + capacity growth); goldens 2k/16k bitwise.

Next (in order, each followed by `logs/slim/tests.sh <tag> 2 3` + goldens `golden.sh <tag> 0 2k` / `1 16k` +
`cmp.py`; never edit library files while a run is in flight — modules are imported lazily):
1. K2c trim (`cute_block_fwd_k2c.py` 1,538 -> ~550, REVIEW_PR9 §2.1): unused constants, K2B_PAIR/QDB/ZR/RPROBE/RW/
   IDLE_LATE/PADSMEM/DYNKV/CPF arms, old producer/conv1 helpers (keep the empty conv1 `acc_prod.acquire_and_advance();
   commit()` handshake), unused pipelines/mbarriers, docstring. Then the host signature shrink (drop wg/w1/w2/ws TMA
   atoms, x16/src/tgt/d/r/dummy_v args) together with `edge_block.FusedEdgeBlock.weights` packing (pack2,
   _m1/_m2_col_perm become dead). Then the runtime `if dbg:` clock stamps (only codegen change: same bits, re-time
   16k; keep REGS_EPI 176 / CTRL 152 / entry 168, min_blocks_per_mp=1, sZ 1024 alignment, sW 64 KB).
   Verify: op dump bitwise + goldens + 16k ms.
2. k0r: collapse the PB=1 / PUNROLL=1 list plumbing and the save_r Constexpr (always 1); k1: the `do_a`/`do_w`
   runtime branches of the single TMA warp (IR changes: verify op dump + timing); set_regs / CP_EVICT_* -> common.py.
3. gpu_pack: drop the single-CTA greedy (PACK_CHUNK=0 path, ~68 lines) or share the greedy body; keep
   DYNAMIS_UMA_PACK_CHUNK only if the ovh test needs chunk=0.
4. graphed_predict: pad_edges still carries the ghost-atom arguments (lo / max_per_ghost, ~10 lines); the base
   `_body` (fairchem dataset_to_tasks) is overridden by GraphedUMACall (could move into it).
5. s1_mma / node_geo_cu second pass with SASS compare (`logs/slim/sass_cmp.py` pattern): drop `#if S1M_ABL ...` and
   other preprocessor arms inside the raw strings, dead `zb_/gb_/wb_`, `ld_h4`, the R_L template parameter.
6. edge_block `_m1_col_perm` / `_m2_col_perm` / `pack2` go once the K2 signature shrinks (gpu_pack docstrings fixed).
   README: refresh the line counts / timing table after K2c.
7. Cut the 9a-9d branches (REVIEW_PR9 §4.3) from this tree: 9a common/reference/gpu_pack/ede/wigner + README skeleton
   + test_uma_fused_small_kernels; 9b k0r/k1/k2c; 9c s1_mma/node_geo_cu; 9d edge_block + test_uma_fused_edge_block
   (+ integration: dynamis_fused/fairchem/fp16/graphed_predict + test_uma_fused_model). Benchmarks that import the
   removed modules (e2e_*, profile_e2e_components, dist_md, test_*.py in benchmarks/uma_fused) must be ported to
   edge_block names or archived (see REVIEW_PR9 §4.4).
