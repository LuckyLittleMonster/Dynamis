# NOTES_HEADCACHE — energy head out of TF32 + persistent, reproducible compile cache

headcache agent, 2026-11-25 17:31-18:45 UTC, worktree `integ`, GPU 3 only (GPU 0 was busy with another agent's
dist_bench at the same time -> host-side contention possible in the 2k timings). No commits.
Backups of every edited file: `logs/headcache/backup/` (uma.pre_headcache.py, README.pre_headcache.md, ...).
Logs / dumps / exact commands: `logs/headcache/` (runs.log = timestamps; run1/3/4/5/6/7.sh = commands; bitcmp.py,
bcdiff.py = compare tools). All runs: `dist_bench.py --system ch4_<k>_mixed --fused --graph --exchanger default
--iters 20 --warmup 3 --clean-exit --dump` (W=1), `DYNAMIS_DATA_DIR=/mnt/home/hqin1/data/uma_fused/ch4_mixed_eq`.

## TL;DR
* (a) **Energy head in FP64** (`FP64EnergyBlock` in `nnp/uma.py`, default on, `DYNAMIS_UMA_HEAD_FP64=0` = off). Same code
  path for stock and fused (both go through `MaskedHeadWrapper.original_head.energy_block`) -> applied to both.
  vs FP32 reference: **16k dE -2.08/-2.10 -> -1.04 eV** (-1.30e-4 -> -6.5e-5 eV/atom), **2k -0.280 -> -0.144/-0.148 eV**;
  forces unchanged (16k 1.46-1.47e-3 -> 1.48-1.49e-3, 2k 1.46-1.47e-3 -> 1.42-1.48e-3 = run-to-run spread of the
  metric); per-call time unchanged (2k 12.29/12.31 -> 11.8-12.4 ms, 16k 49.95/50.57 -> 48.9-51.2 ms).
  Matches the fp32ref prediction (h64dflt: 16k -1.037, 2k -0.147).
* (b) **Persistent compile cache + per-size cache keys** (`dynamis_model/compile_cache.py`, called at `nnp/uma.py` import
  and in `UMAModel.__init__`, size key set in `UMAModel._run_inference`). Process A with an EMPTY cache dir populates
  it; fresh processes B and C give **bitwise identical energy + forces to A at 2k and at 16k** (A4/B4/C4, the 16k run
  of A in between its 2k and B's 2k). Warm start 40-43 s to the first result vs 98-114 s cold.
* Root causes found (two, not one):
  1. **FX-graph cache entries of different system sizes share one key** (dynamic shapes; they differ only in a guard
     `N <= 1998` vs `N <= 16002`) but contain different code (inductor generates from the size hints of the compiling
     call). The lookup takes the first entry in file-name order whose guards pass -> after a 16k run, a fresh 2k
     process loaded the 16k-compiled graph: 2k A vs B forces 3.3e-4 rel (energy equal), while B == C bitwise.
     Fix: a no-op post-grad custom pass whose `uuid()` carries the node count -> enters the FX-graph and AOTAutograd keys.
  2. **Autotune choices** (`*.best_config`): reduction configs picked by timing; a process that re-autotunes gets
     different kernels -> 6e-4 force / ~1e-2 eV energy differences. They are reused across processes only if the key
     matches: my first size-key attempt via `torch.compiler.config.cache_key_tag` also enters the autotune key and
     made EVERY process re-autotune (all 242 best_config files rewritten by each process; A3/B3/C3 all different,
     6.1e-4) -> replaced by the custom-pass key (autotune key untouched).
* Optional `DYNAMIS_INDUCTOR_DETERMINISTIC=1` (`torch._inductor.config.deterministic`, torch 2.13) is NOT a substitute:
  two cold processes in two separate empty dirs still differ at 2k (DC vs DD: 6.5e-4 forces, 1e-3 eV; 50 of 135
  best_config choices differ between their dirs, incl. reduction kernels) although at 16k cold det-mode runs agreed
  (DA == DA5 == A4). Cost of the mode: none measurable (2k 11.65-12.05, 16k 49.45-50.02 ms). Left off by default;
  the persistent, shared cache is the mechanism. Within a populated cache det mode is reproducible too (DA5 == DB5).
* Observation: at 16k every fresh autotune so far gave the same bits (A3 == A4 == DA == DA5 == D4); at 2k fresh
  autotunes differ almost every time (A vs A3 vs A4 vs DA vs DC vs DD all different, ~6e-4) -> 2k timings are close
  between configs (small kernels), so timing noise decides.

## (a) Energy head out of TF32
Implementation (`dynamis_model/src/dynamis_model/nnp/uma.py`):
* `FP64EnergyBlock(inner)`: wraps fairchem's `MLP_EFS_Head.energy_block` (Sequential Linear-SiLU-Linear-SiLU-Linear,
  [N,128] -> [N,1]); forward: x -> fp64, each Linear as `F.linear(y, W.double(), b.double())`, SiLU in fp64, result cast
  back to x.dtype (fp32). Weights are NOT copied: the Linears are still MOLE layers when UMAModel.__init__ runs and the
  MOLE merge (first predict) replaces them in place inside the Sequential; fairchem's `model.to(fp32)` would also cast
  any stored fp64 copy back. Cast per call = 6 tiny cast kernels (fused by inductor).
  A non-Linear layer with parameters (unmerged MOLE, merge_mole=False) goes through `torch.func.functional_call` with
  fp64 tensors (not exercised: both measured paths merge MOLE).
* Why FP64 and not "fp32 without TF32": `fused_inference_settings` forces tf32=True and inductor bakes the matmul
  precision at compile time; a DGEMM is never TF32 regardless of `allow_tf32` / `float32_matmul_precision`, inside
  torch.compile and inside the whole-call CUDA graph. Unit check: compiled under allow_tf32=True, max |dE_atom| vs an
  fp64 reference 1.1e-8 (TF32 head: 1.1e-4).
* Installed in `UMAModel.__init__` on `main_model.output_heads["energyandforcehead"].head.original_head` (the head
  MaskedHeadWrapper uses for both its num_local branch and the fallback); graphed_predict's atom-padding
  `_MaskedEnergyBlock` wraps it transparently. The per-atom energies are summed in fp32 as before (fixed order).
* First attempt bug (logged): checking `isinstance(layer, nn.Linear)` at install time found MOLE layers -> not installed;
  the H0a_* runs are therefore "head off" (renamed). Fixed by dispatching per layer at call time.

| W=1 fused graph (defaults) vs FP32 ref | 2k dE eV | 2k F rel | 16k dE eV | 16k dE/atom | 16k F rel | 16k F max |
|---|---|---|---|---|---|---|
| head off (H0a, H0b) | -0.280 / -0.280 | 1.47e-3 / 1.46e-3 | -2.078 / -2.098 | -1.30e-4 | 1.47e-3 / 1.46e-3 | 1.1e-2 |
| **head FP64** (A4; A,B,C and DA identical within +-0.01 eV) | **-0.144** | 1.48e-3 | **-1.036** | **-6.5e-5** | 1.48e-3 | 1.2e-2 |
| fp32ref prediction (h64dflt) | -0.147 | 1.47e-3 | -1.037 | -6.5e-5 | 1.48e-3 | 1.1e-2 |
(H0a vs H0b differ by 0.02 eV / 6e-4: different autotune state, see (b).) Stock path (UMAModel turbo, not fused; S_2k, run5.sh): 2k dE **-0.397 -> -0.231 eV**
(fp32ref `stock` before vs now), forces 1.40e-3 -> 1.49e-3 (stock keeps fairchem's own fp32 atomics: ~4.8e-4 run-to-run
force noise per NOTES_DET, so the force metric is +-0.1e-3 noisy there; the head does not change forces in the fused
path), 23.1 ms/call. pytest `test_uma_pbc_offsets.py test_uma_fused_single_gpu.py` (DYNAMIS_DATA_DIR=.../baselines):
**4 passed** (logs/headcache/pytest.log).

Per-call time (dist_bench median of 20, ms; GPU 3; another agent ran dist_bench on GPU 0 concurrently -> host noise):
| | 2k | 16k |
|---|---|---|
| head off H0a / H0b | 12.29 / 12.31 | 50.57 / 49.95 |
| head FP64: A, B, C / A3, B3, C3 / A4, B4, C4 / DA | 11.94, 12.28, 11.82 / 12.08, 12.42, 11.86 / 11.97, 12.20, 11.95 / 11.87 | 51.23, 50.00, 50.66 / 50.48, 49.54, 48.91 / 49.52, 49.13, 50.08 / 49.57 |
=> unchanged (spread of the same config ~0.6 ms at 2k, ~2 ms at 16k).

## (b) Cross-run bitwise reproducibility: persistent compile cache
### What is in the inductor cache dir and which part matters
| item | location in TORCHINDUCTOR_CACHE_DIR | effect on bits |
|---|---|---|
| autotune choice per Triton kernel | `<2ch>/<hash>.best_config` (JSON: XBLOCK/R0_BLOCK/num_warps/num_stages + configs_hash); ALSO bundled in each FX entry | **decides** reduction order (pointwise configs do not change numerics) |
| FX graph cache (compiled output code, per graph key + shape guards) | `fxgraph/<key>/<entry>` | **decides** which code runs (size hints) when several sizes share a key |
| AOTAutograd cache (fwd/bwd joint, refers to FX entries) | `aotautograd/` | same as above (its key includes the custom pass uuid too) |
| Triton binaries | `triton/<dev>/` (unless TRITON_CACHE_DIR) | time only |
| generated kernel sources | `<2ch>/<hash>.py` | time only |
Not involved: coordinate-descent tuning (off: `coordinate_descent_tuning=False`, max_autotune off -> GEMMs are cuBLAS
heuristics, no timing), user `@triton.autotune` (none in fairchem or dynamis_model; our Triton/CuTe kernels have fixed
configs), dynamo PGO state (no `dynamo/` dir written). Default before this change: `/tmp/torchinductor_hqin1`
(node-local, shared by every run of the user on that node, 6 GB, entries of all sizes / code versions).
Ablation (run6.sh, copies of the populated cacheV, fresh processes vs A4):
| copy | 16k | 2k |
|---|---|---|
| D: all `*.best_config` deleted, fxgraph/aotautograd kept | **bitwise == A4** | **bitwise == A4** |
| E: fxgraph + aotautograd deleted, best_config kept (full recompile, 89.9 s to first result) | **bitwise == A4** | - |
D re-autotuned only 12 kernels (of 476 best_config entries; 1 reduction picked differently, R0_BLOCK 4 -> 1, without
changing the bits): in torch 2.13 an FX-graph cache entry BUNDLES its compiled Triton kernels already narrowed to the
autotuned config (TritonBundler / static launchers), so an FX hit reuses the choices even without best_config files,
and best_config files make a recompile (FX miss) reuse them. Both live in the same dir -> keep / share the whole dir.
So the bits are decided by (1) which compiled graph is loaded (FX/AOT entry, size hints) and (2) the autotune choices
(bundled in that entry or in best_config). Everything else (triton binaries, sources) only costs time.

### Experiments (W=1, fused graph defaults; bitwise = energy AND all forces identical)
| batch | cache | result |
|---|---|---|
| A,B,C x (2k,16k), no size key (cacheY, empty before A) | persistent dir | 16k: A == B == C bitwise. 2k: B == C bitwise, **A != B (3.3e-4 F, dE 0)**: B/C loaded the 16k-compiled graph (`hk/ngd...` guard N<=16002 sorts before the 2k entry `hk/vfj...` N<=1998) |
| H0a (head off, cacheX cold) vs H0b (head off, cacheX, cache_key_tag code) | | 6.5e-4 / 2e-2 eV (16k): re-autotuned |
| A3,B3,C3, size key via `torch.compiler.config.cache_key_tag` (cacheZ; v1, discarded) | | all three different (2k 6.1-6.4e-4, energies too); 16k A3 == C3 by chance. Every process rewrote all best_config files (mtime histogram) = autotune cache never hit |
| **A4,B4,C4, size key via custom-pass uuid (cacheV, empty before A4)** | | **2k: A4 == B4 == C4 bitwise; 16k: A4 == B4 == C4 bitwise**; best_config files written only during A4 (255, 18:11-18:15), none by B4/C4 |
| D4 / E4 ablation on copies of cacheV (see above) | | 16k D4 == E4 == A4, 2k D4 == A4 bitwise |
| det mode: DA (cacheW, v1 code), DA5 / DB5 (cacheU, cold / warm), DC / DD (two separate empty dirs) | | 16k: DA == DA5 == DB5 == A4 bitwise; 2k: DA, DC, DD, A4 all pairwise different (6.0-6.5e-4) |
Commands: `logs/headcache/run1.sh abc` (A,B,C,H0b), `run3.sh` (A3,B3), `run4.sh` (C3, DA), `run5.sh` (A4,B4,C4, DA5/DB5,
stock, pytest), `run6.sh` (ablation). Compare: `python logs/headcache/bitcmp.py A.npz B.npz ...`;
accuracy: `python benchmarks/uma_fused/cmp_ref_mixed.py /mnt/home/hqin1/data/uma_fused/fp32ref_mixed logs/headcache A4 H0a`.

### Implementation (`dynamis_model/src/dynamis_model/compile_cache.py`, documented also in `dynamis_model/README.md`)
* `configure_compile_cache()` (idempotent; at the top of `nnp/uma.py` before fairchem is imported, and in
  `UMAModel.__init__`): cache dir = `TORCHINDUCTOR_CACHE_DIR` if the user set it (but NOT if it equals torch's own
  `/tmp/torchinductor_<user>` default: inductor exports that into os.environ on first use, which importing fairchem
  triggers) else `DYNAMIS_COMPILE_CACHE_DIR` else `$XDG_CACHE_HOME/dynamis/inductor` (= `~/.cache/dynamis/inductor`, on
  the shared NFS home here -> shared by all nodes). Forces `fx_graph_cache`, `autotune_local_cache`,
  `enable_autograd_cache` on (torch defaults; `TORCHINDUCTOR_FORCE_DISABLE_CACHES=1` still wins).
  `DYNAMIS_COMPILE_CACHE=0`: leave torch's defaults alone. `DYNAMIS_INDUCTOR_DETERMINISTIC=1`: inductor deterministic mode.
* `set_size_tag(N)` (every `_run_inference`, N = `data.pos.shape[0]` = nodes incl. ghosts / atom padding; a python
  attribute write only when N changes): installs `_SizeKeyPass` as `torch._inductor.config.post_grad_custom_pre_pass`
  (wrapping a user pass if one was set), no-op on the graph, `uuid() = ("dynamis-size-key", "n<N>", inner uuid)`.
  Custom-pass uuids are in the FX-graph and AOTAutograd keys, not in the autotune key. `DYNAMIS_COMPILE_CACHE_SIZE_TAG=0`
  disables it. Verified on CPU: same N -> fxgraph_cache_hit, other N -> miss (separate entry).
* Cost: none at run time; disk: each (graph, N) entry ~20 MB for the two big UMA graphs (fwd/bwd) -> a W>1 run whose
  per-rank N changes adds entries; prune with `rm -rf` (an empty dir is always valid).

### Keying, sharing across machines
* best_config file name = sha256(kernel source file basename (= hash of the generated source, which embeds
  size_hints, the device properties: compute capability 10.0, 152 SMs, ... and triton_meta) + cache_key_tag) + torch_key
  (hash of torch's own sources); content also carries `configs_hash` (the candidate list) -> a different GPU model,
  torch build or triton version MISSES (re-autotunes, adds entries) instead of reusing a wrong choice.
* FX-graph / AOTAutograd keys: graph + inductor config (incl. our size pass uuid) + torch version + device + triton
  version; entries then selected by shape guards.
* Sharing: point all machines at the same dir (`DYNAMIS_COMPILE_CACHE_DIR=/shared/path`, e.g. the default under the NFS
  home), or copy the directory (`cp -a` / rsync / tar) to another machine with the same GPU model and the same
  torch/triton build. Writes are atomic (tmp file + rename), concurrent processes are safe. Caveat: two processes that
  autotune the SAME kernel at the same time (two cold W>1 ranks with equal N, or two simultaneous first runs) each
  use their own pick; the file keeps the last writer -> that first run may differ from all later ones. Populate the
  cache with one run (any W) before production / comparison runs, or use `DYNAMIS_INDUCTOR_DETERMINISTIC=1`.
* Empty cache works: A4 (empty dir) first call 113.7 s (2k) / 97.5 s (16k, its own size cold) vs warm 40.5-42.8 s;
  results equal to the later warm processes.
* Within one process: once a graph is compiled for N1, a later call with N2 that passes its guards reuses it (no
  recompile) -> a process that runs 16k then 2k computes 2k with the 16k-compiled code. MD keeps N fixed per rank, so
  this only matters for scripts that mix sizes.

## Files changed (backups in logs/headcache/backup/)
* `dynamis_model/src/dynamis_model/nnp/uma.py`: import-time `configure_compile_cache()`, `FP64EnergyBlock` +
  `_install_fp64_energy_head`, UMAModel.__init__ (configure + head install), `_run_inference` (`set_size_tag`).
* NEW `dynamis_model/src/dynamis_model/compile_cache.py` (v1 with cache_key_tag kept as
  `logs/headcache/backup/compile_cache.v1_cachekeytag.py` - do not use).
* `dynamis_model/README.md`: "Compile cache and reproducibility (UMA)" section (env table).
* tools: `logs/headcache/bitcmp.py`, `logs/headcache/bcdiff.py`.

## Open
* W>1 reproducibility with the persistent cache not re-measured here (only GPU 3). Expected to hold (per-rank N keys;
  the exchanger index_add_ caveat of NOTES_DET remains).
* Machine-independent bits WITHOUT sharing the cache would need every timing-based choice removed; inductor's
  deterministic mode does not achieve it here (DC != DD at 2k). Options not tried: `TORCHINDUCTOR_BATCH_INVARIANT=1`,
  forcing single configs (e.g. `triton.autotune_pointwise=False` plus a persistent-reduction config pin), or shipping a
  pre-populated cache dir with the code (per GPU model / torch build).
* Which 2k kernels flip: not bisected (bcdiff.py lists the differing best_config entries; mapping them to kernel
  sources would take a TORCH_LOGS=output_code run).
* The cache key does not include E (edge count): processes compiling the same N at a different E (restart from a later
  frame) load the entry compiled for the first E -> deterministic given the cache, but a different cache history
  can give different code.
