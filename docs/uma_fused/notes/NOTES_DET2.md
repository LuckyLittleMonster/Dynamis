# NOTES_DET2 — the 2k "alternative result" (forces 2.5e-4 apart, energy bitwise) = inductor dynamic_scale_rblock

det2 agent, 2026-11-25 21:38-23:30 UTC, worktree `Dynamis-wt/det2` (copy of `slim`), GPU 3 only. No commits.
Data: `DYNAMIS_DATA_DIR=/mnt/home/hqin1/data/uma_fused/ch4_mixed_eq` (`ch4_2k_mixed` N 1998 E 69092 / `ch4_16k_mixed`),
UMAModel(fused=True, fused_graph=True), compiled, W = 1 (same path as slim's `golden.sh`).
Logs: `logs/det2/runs.log` (timestamps of every process), `logs/det2/r/<tag>.{log,npz}` (probe dumps),
`logs/det2/b/` (timing), backups `logs/det2/backup/*.pre_det2.py`. Private compile caches (copies of
`~/.cache/dynamis/inductor` taken 21:39): `logs/det2/cache` (torch default = old behaviour), `logs/det2/cache_v2` (fix).

## TL;DR
* Root cause: **torch inductor `dynamic_scale_rblock`** (default on). For a looped reduction kernel with ONE config
  ("only 1 config", so nothing is stored in the autotune cache) whose register use limits occupancy, inductor compiles
  an extra variant with R0_BLOCK halved at the first launch and picks between the two **by timing**. At 2k both
  variants take the same time -> per-process coin flip; different R0_BLOCK = different summation order. Not a race,
  not uninitialised memory, not cuBLAS, not our kernels.
* Two kernels of the captured backward graph (2k) flip independently: the RMSNorm(-type) backward reductions
  `triton_red_fused_add_clone_copy_div_expand_index_select_mul_pow_select_..._14` (norm_1 of block 3, R0_BLOCK
  1024 / 512) and `..._mul_pow_slice_...` (1024 / 512) -> 4 result groups observed (n = 17 / 11 / 6 / 1 of 35
  instrumented + uninstrumented processes). Energy is never affected (the flipped kernels are backward only).
  16k: the timing difference is large enough that the same variant wins every time -> "never at 16k".
* Fix (one library edit, `dynamis_model/src/dynamis_model/compile_cache.py`, `configure_compile_cache()`):
  `torch._inductor.config.dynamic_scale_rblock = False` unless `DYNAMIS_INDUCTOR_SCALE_RBLOCK=1`; set before the
  `DYNAMIS_COMPILE_CACHE=0` early return so it applies with or without the persistent cache. The flag is baked into
  the generated code (inductor_meta) and enters the FX-graph key -> the first process after the change recompiles
  (2k cold ~2 min, 16k first call 105 s), later processes load it.
* Verified (probe2, 3 calls per process): **2k: 21 fresh processes (1 populating + 20, two at a time, with 16k runs alongside) all bitwise
  identical** (energy + forces, 3 calls each); **16k: 5 fresh processes bitwise identical**. Every Triton kernel in
  the loaded modules then has exactly one launcher (`kinfo`: 187 kernels nl=1; before: 42 single-config looped
  reductions eligible for scaling). Accuracy vs fp64 reference unchanged (2k forces 1.471e-3 rel, dE -0.146 eV;
  before 1.43-1.45e-3 / -0.152 eV, the spread of the old groups). Cost: see "Timing".
* Same mechanism very likely explains NOTES_DET's open item (fused per-op mode, 1 of 3 processes 2.6e-4 apart) and
  part of NOTES_HEADCACHE's "cold processes differ at 2k" (scale choices are never cached).

## How it was localised (tools in `benchmarks/uma_fused/det2/`)
* `probe2.py`: fresh process, `--calls 3`, dumps E/F per call; optional instrumentation, all env-gated:
  `DYNAMIS_DET2_STASH=1` (+ the debug hook in edge_block, now REVERTED) clones every backward stage of every edge
  block (S1 dh/ddinv, S2 da0-2, S3 dx/dD/drad, dh GEMM, dout, x, sz, sg) inside the whole-call capture;
  `DET2_EXTERN=1` wraps inductor `extern_kernels.mm/bmm/addmm`; `DET2_KMOD=<module prefix>` wraps
  `CachingAutotuner.run` (args after the launch, `DET2_PRE=1` also before); `DET2_WIN=mod:l0:l1[,..]` restricts to
  wrapper lines and copies into buffers preallocated during the eager warm-up (no graph-pool allocation in the capture
  -> low perturbation; plain clones made the effect disappear: 11/12 and 6/6 one group). Always records `kinfo` =
  chosen launcher config + autotune cache state of every Triton kernel, and `pycode` = loaded inductor modules.
* `cmp2.py` groups dumps by forces and lists stage shas in backward order; `cmpext.py` the same per GEMM / kernel.
* Steps: (1) edge-block stash, 18 processes, 3 groups: the fused stages are a deterministic function of their inputs
  (block 3 identical in the 40 % group, first difference = dout of block 2, i.e. in the compiled code between);
  (2) no atomics in any loaded inductor kernel (`'atomic_add_found': True` nowhere), no cache writes, all
  multi-config kernels are autotune-cache hits; (3) GEMM in/out: every GEMM is a function of its inputs;
  (4) kernel window: first diverging launch = red_..._14 at wrapper line 5952 with ALL inputs (pre-launch, incl.
  the in-place buffer) bitwise equal -> different binary; `kinfo`: R0_BLOCK 512 vs 1024 with
  `autotune_cache_state: only 1 config, only_config R0_BLOCK 1024` -> `_dynamic_scale_rblock` + timing choice.
* Ruled out on the way: S3 split-node mode (N <= 4000) — block-3 S3 outputs bitwise equal across groups, its cp.async
  ring has the __syncwarp after wait_group; cuBLAS(Lt) per-process heuristics (all GEMM outputs equal given equal
  inputs); CUBLAS_WORKSPACE_CONFIG (not needed); Triton best_config cache (all hits, no writes); uninitialised padding
  rows (masked compares; no effect on real rows).

## Timing (dist_bench W=1 `--fused --graph --exchanger default --iters 20 --warmup 3`, GPU 3 alone, `logs/det2/timing.sh`)
| ms/call median (one process each) | runs | mean |
|---|---|---|
| 2k, fix (scale_rblock off, cache_v2) | 12.29, 11.44, 12.21, 12.02 | 11.99 |
| 2k, torch default (scale on, old cache) | 11.24, 11.85, 12.06, 11.29 | 11.61 |
| 2k, "det" variant (scale on, always the halved kernel; tested, NOT in the library) | 11.87, 12.03 | 11.95 |
| 16k, fix | 49.28, 49.35 | 49.32 |
| 16k, torch default | 49.07, 49.01 | 49.04 |
| 16k, "det" variant | 49.11 | |
=> cost <= ~0.3-0.4 ms (2k: inside the 0.85 ms run-to-run spread; 16k +0.27 ms = 0.55 %, although fix and default
give BITWISE IDENTICAL 16k results, i.e. at 16k the timing always kept the unscaled kernels -> probably noise).
Bits of the timing dumps: 2k fix a/b/c/d bitwise equal (4 more fresh dist_bench processes), 16k fix a/b equal,
16k fix == 16k default bitwise (energy -16503706.629719 = slim base), 2k fix vs default 6.2e-4 (= the scale choice).
"det" variant (`logs/det2/compile_cache.with_det_option.py`, `DYNAMIS_INDUCTOR_SCALE_RBLOCK=det`: patch
`CachingAutotuner._dynamic_scale_rblock` to keep only the most-halved candidate, no recompile needed): 10/10 fresh
2k processes bitwise; 16k result differs from the default (takes the halved kernels), same speed. Kept out of the
library (monkeypatches a private torch method); option if the 2k cost of the plain fix ever turns out real.

## Library edits to port (minimal)
* `dynamis_model/src/dynamis_model/compile_cache.py` (diff vs `logs/det2/backup/compile_cache.pre_det2.py`): the
  `dynamic_scale_rblock` block at the top of `configure_compile_cache()` (8 lines + comment). Nothing else:
  `edge_block.py` is back to the slim version (debug stash removed; the validation ran with that hook present but
  disabled — `DYNAMIS_DET2_STASH=0`, identical code path).
* Suggested regression check: 3-4 fresh `probe2.py` processes at 2k sharing one cache dir -> `cmp2.py` one group.
* Note for the shared cache `~/.cache/dynamis/inductor`: the new key means one cold compile per size after porting.

## Open
* The task named `experiments/exp_datasets/baselines/ch4_2k_splited.xyz`; all runs here used `ch4_2k_mixed` (the
  dataset of the slim reproducer). Checked at the end with the FINAL library state (edge_block reverted, plain fix):
  `ch4_2k_splited` (`DATA=/mnt/home/hqin1/git/Dynamis/experiments/exp_datasets/baselines`), 7 fresh processes
  (S0-S3, T1-T3) **bitwise identical** (E -2060594.961297).
* Other inductor runtime choices that are timed but not cached would show the same symptom (e.g. coordinate-descent
  tuning, `max_autotune`): both are off in Dynamis today; keep them off or make sure their results are cached.

## Exact commands
* fresh-process probe: `CACHE=<cache dir> [DATA=<data dir>] DYNAMIS_DET2_STASH=0 logs/det2/run1.sh <tag> [system]`
  (loop: `logs/det2/loop.sh <prefix> <n> [system]`), compare: `python benchmarks/uma_fused/det2/cmp2.py "logs/det2/r/<glob>.npz"`.
* low-perturbation kernel localisation (what found it): `DYNAMIS_DET2_STASH=0 DET2_EXTERN=1 DET2_KMOD=cvvgvy5kyj
  DET2_WIN=cvvgvy5kyj:5940:5980 DET2_PRE=1 logs/det2/loop.sh o 5` + `cmpext.py` (module / line numbers are those of
  the 2k backward graph in `logs/det2/cache`; they change with every recompile).
* timing: `logs/det2/bench.sh <tag> <2k|16k> <0|1|det>` (dist_bench, golden.sh settings; 0 = fix + cache_v2; `det` only
  with `logs/det2/compile_cache.with_det_option.py` copied over compile_cache.py -- the library no longer has it).
* `logs/det2/cache*` are private ~460 MB cache copies (safe to delete).
