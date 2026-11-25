# NOTES_HOST — cutting the host gaps of the fused UMA-s predict (2k atoms) — whole-model CUDA graph

Host agent, 2026-11-24 18:05- UTC, worktree `/mnt/home/hqin1/git/Dynamis-wt/host` (copy of int2), GPU 3, no commits.
`source /mnt/home/hqin1/git/Dynamis-wt/host/wt_env.sh`; timing under `flock /mnt/home/hqin1/data/uma_fused/gpu3.lock`.
Root scripts' `/Dynamis-wt/int2/` paths changed to `host` (run_*.sh, run_profile_components.sh).

## TL;DR (19:05)
* Host gaps at 2k came from ~400 kernel launches + Python/dynamo/autograd per predict (GPU busy 9.6 ms of 14-16 ms
  wall) and 25 host syncs, all OUTSIDE the model (AtomicData.clone validate x~20, MOLE check x4, collate x1); the
  compiled model + fused op are sync-free.
* `graphed_predict.GraphedPredict(pred, pad=1.01)`: one manual CUDA graph of the whole predict (compiled fwd + fused
  op + autograd forces + denorm + collation), static inputs, edges padded to E_cap with zero-contribution self-loops ->
  no re-capture on neighbour-list changes. e2e TF32 compiled, RAD_FOLD=1: **2k 15.3-15.8 -> 9.96-10.03 ms
  (`gp(data)` 9.43-9.45 = GPU busy, host gaps ~0)**; **16k 58.9 -> 54.0-54.2 (53.3-53.4)**; RAD_FOLD=0: 2k 16.25 -> 10.56,
  16k 62.1 -> 59.0. First predict after a nbr-list change: **2k 13.1-13.3 ms** (ungraphed 20-21), **16k 59.5** (ungraphed
  61-62); growth past E_cap: re-capture without warm-up, 2k 38.8 ms once.
* Correctness: with `torch.use_deterministic_algorithms(True)` graphed == ungraphed **bitwise** (forces, energy, also
  after a nbr change / re-capture, also on padded input); default mode differences = fairchem's atomics noise.
  Padding vs no padding: rounding-order level (energy 6e-10 rel).

### Official command (H19, 18:58-19:05, logs/host_wg_*.log): `e2e_forces.py --compile --system <sys> --graph cap --epoch
--iters 20 --perturb 0.05 --whole-graph` (new flags `--whole-graph`, `--pad 1.01`; `./run_host_e2e.sh <tag> <sys>:<fold>`,
`EXTRA="--whole-graph"`), ms / predict:
| system | fold | fairchem | fused whole-graph | (int2 ungraphed, NOTES_MERGE) | 1st/2nd/3rd after nbr change: fairchem | fused | forces vs fairchem |
|---|---|---|---|---|---|---|---|
| 2k | 1 | 22.17 | **10.01** | 14.17 | 47.6 / 22.6 / 22.3 | **13.1 / 10.3 / 10.3** | 8.26e-4 |
| 16k | 1 | 120.70 | **54.61** | 57.40 | 185.8 / 121.4 / 120.9 | **59.4 / 54.9 / 54.9** | 1.05e-3 |
| 2k | 0 | 22.05 | 10.53 | — | 47.9 / 22.7 / 22.6 | 13.8 / 10.8 / 10.8 | 8.19e-4 |
| 16k | 0 | 120.65 | 58.39 | — | 193.2 / 120.7 / 120.4 | 63.4 / 58.5 / 58.5 | 1.05e-3 |
Speedup vs fairchem: 2k 2.21x, 16k 2.21x (fold). Forces vs fairchem unchanged (NOTES_B: 8.5e-4 / 1.03e-3).
Backup of the pre-change script: `benchmarks/uma_fused/.e2e_forces_pre_host_backup.py`.

## Starting point (NOTES_A "merge fix", NOTES_MERGE)
2k TF32 compiled cap+epoch: wall 15.75 ms, GPU busy 11.26, host gaps 4.49 ms (29 %). int2 e2e: fold 14.17 ms (2k),
57.40 (16k); fairchem 21.6 / 121.1.

## Plan
1. CPU profile + host-sync listing of one ungraphed fused predict (`e2e_graph.py --prof --syncs`).
2. Manual `torch.cuda.graph` capture of the whole `predict` model call (compiled forward + fused op in cap mode
   recording its kernels directly + autograd forces + denorm/collate) with static input buffers:
   `dynamis_model/nnp/uma_fused/graphed_predict.py::GraphedPredict`.
3. Neighbour-list change: first key (N, E, epoch) -> re-capture; final design: edge padding to E_cap (no re-capture).

## New files
* `dynamis_model/src/dynamis_model/nnp/uma_fused/graphed_predict.py` — `GraphedPredict(pred)(data)` -> dict
  (energy [1], forces [N,3]); outputs are static graph tensors (clone to keep).
* `benchmarks/uma_fused/e2e_graph.py` — ungraphed vs graphed, `--perturb`, `--grow`, `--fairchem`, `--prof`, `--syncs`,
  `--deterministic`, `--no-tf32`; env `GP_PAD`, `GP_FAST` (re-capture without warm-up, default 1), `SEED`, `RAD_FOLD`.
* `benchmarks/uma_fused/trace_busy.py` — GPU busy / idle / gaps of a torch-profiler chrome trace.
* `run_host.sh <tag> <system>:<fold> ...` — sequential e2e_graph runs under the gpu3 lock (logs/host_<tag>_*.log).
* Modified: `fused_block_v3.py` — `CAPTURE_TOKEN` (geometry pack shared by the blocks inside one outer capture);
  backup `.fused_block_v3_pre_host_backup.py`. No other library file changed.

## How to use (current best)
```python
from dynamis_model.nnp.uma_fused.fused_block import set_topology_epoch
from dynamis_model.nnp.uma_fused.graphed_predict import GraphedPredict
# pred: fairchem predict unit, compiled, fused blocks patched with cuda_graph="cap" (e2e_forces.patch), RAD_FOLD ok
gp = GraphedPredict(pred, pad=1.02)      # pad=None: exact edge count, re-capture (~60-170 ms) per nbr-list change
set_topology_epoch(k)                    # bump at every neighbour-list rebuild (as before)
out = gp(data)                           # {'energy': [1], 'forces': [N,3]} static graph tensors (overwritten next call)
```
e2e: `GP_PAD=1.02 RAD_FOLD=1 python benchmarks/uma_fused/e2e_graph.py --system ch4_2k_splited --iters 20 --perturb 0.05`
(always compiled TF32, v3 cap + epoch; `./run_host.sh <tag> <system>:<fold> ...` runs a list under the gpu3 lock).
Why this works where `torch.compile(mode="reduce-overhead")` failed (NOTES_B 4b): cudagraph trees graph each dynamo
region separately (fairchem has 8+ regions: graph breaks at `@torch.compiler.disable` code and our custom op), still
run the ~25 host syncs of predict() between them, and in their eager warm-up our op returns tensors from its own graph
pool ("storage data ptrs are not allocated in pool"). A manual `CUDAGraph` capture around the whole
`_run_inference` (+ sync-free clone and collation) spans all regions, the eager glue, the autograd backward and our op
(which records its kernels directly when it sees an outer capture), and the syncs live outside it (input prep only at
capture time).
Caveats: single system; fairchem's merged-MOLE composition check runs only at (re)capture; the fused op's lazy
capacity check runs at each eager topology rebuild (with an epoch) — without an epoch the in-graph re-pack has no
overflow check; MOLE composition / dataset / dtype change -> re-capture (key).

## Experiments
### H1 (18:08) where the host time goes — 2k, RAD_FOLD=1, ungraphed cap+epoch (logs/host_h1_2k.log, host_prof_eager_*.json)
* Host syncs per `pred.predict(data.clone())`: **25, none inside the model** (compiled fwd/bwd + fused op are sync-free):
  ~20 in `AtomicData.clone()` -> `validate()` (natoms.sum().item(), int(batch.max()) x8, nedges.sum().item(); once in
  the caller's clone, once in predict's own `data.to(dev).clone()`), 4 in `on_predict_check` (merged-MOLE composition
  check: boolean-mask index + .to(device) of CPU tensors), 1 in `collate_predictions` (`preds[data.batch == i]`).
* torch profiler CPU (49 ms profiled, ~3x inflated): dynamo-compiled regions 8+ (graph breaks at fairchem's
  compiler.disable regions / our custom op), two CompiledFxGraph calls (fwd 5.5 ms self, bwd 3.7 ms self profiled),
  cuLaunchKernel x224 + cudaLaunchKernel x170 (~13.6 us each under the profiler), cudaMemcpyAsync x81, aten mm/addmm/bmm
  x52 (cuBLAS outside inductor), our op fwd 1.24 / bwd 0.77 ms self (graph replays + gathers + Python).
  => ~400 launches + Python/dynamo/autograd per predict; the GPU work is ~9.6 ms.
* 1st capture attempt failed: `static.clone()` inside the capture -> validate() sync -> cudaErrorStreamCaptureUnsupported.
  Fix: `graphed_predict.fast_clone` (same tensor clones, no validate) inside the captured body.

### H2 (18:12) whole-predict CUDA graph, 2k, RAD_FOLD=1, `--perturb 0.05` (logs/host_h2_2k.log)
| | ms / predict |
|---|---|
| ungraphed (cap+epoch, `pred.predict(data.clone())`) | 14.36 |
| **GraphedPredict, `gp(data.clone())` (same caller as e2e_forces)** | **9.96 (1.44x)** |
| GraphedPredict, `gp(data)` (MD driver, no caller clone/validate) | **9.38** |
| host time of one graphed call incl. data.clone() | 1.04 |
| first capture (2 warm-ups + capture) | 79 |
Forces graphed vs ungraphed rel 7.91e-4 (max abs 3.8e-3), energy diff 8.4e-3 eV = the run-to-run noise of the
ungraphed path itself (7.61e-4; graphed run-to-run 7.75e-4): fairchem TF32 compiled is not reproducible run to run.
Neighbour-list change (E 79740 -> 79210, epoch bumped): ungraphed 26.3 / 15.2 / 15.1 ms then 14.26 steady;
**graphed 70.6 / 10.4 / 10.3 ms then 9.94** (1st call = 1 ungraphed warm-up whose result is returned + re-capture).
Perturbed forces graphed vs ungraphed rel 3.1e-4 (max abs 8.9e-3).

### H3 (18:14) 16k, RAD_FOLD=1, TF32 (logs/host_h3_16k.log; old recapture = 1 side-stream warm-up + capture)
ungraphed 58.29 ms -> **graphed 54.16 (gp(data) 53.48)**, -4.1 ms (host gaps + geo pack shared inside the capture);
first capture 224 ms; forces graphed vs ungraphed rel 9.88e-4 (ungraphed run-to-run 9.87e-4); peak mem 54.3 GB.
Nbr-list change (E 580148 -> 578534): ungraphed 65.9 / 58.0 / 57.9; graphed **331** / 54.7 / 54.7 (side-stream
warm-up: allocations cannot reuse the old graph's pool -> cudaMalloc of GBs). Perturbed forces graphed vs ungraphed
rel 3.10e-4 max abs 1.59e-2 == ungraphed run-to-run on the same input (3.14e-4, 1.40e-2).

### H4 (18:16) FP32 mode 2k, RAD_FOLD=0 (logs/host_h4_2k_fp32.log) — is anything bitwise reproducible?
No: FP32 ungraphed run-to-run forces rel 3.37e-4 (fairchem's scatter/index_add atomics in fwd/bwd, amplified), so
bitwise graphed == ungraphed cannot be tested e2e; graphed vs ungraphed = 3.63e-4 = noise. (The fused op itself is
bitwise identical by construction: the outer capture records exactly the kernels its own cap-mode graphs replay, same
buffers; NOTES_B showed cap-graph == eager bitwise at op level.) FP32: ungraphed 23.38 -> graphed 19.46 (18.83 no clone).

### Geometry pack shared inside the outer capture (fused_block_v3.CAPTURE_TOKEN)
Before: inside any outer capture every block re-packed d / dinv (index_select x2 + masked_fill over Ep_cap rows).
Now GraphedPredict sets a per-capture token; blocks 2-4 hit block 1's pack recorded in the same capture (valid at replay:
same order). Unknown capturers (token None) keep the old always-re-pack behaviour. Backup `.fused_block_v3_pre_host_backup.py`.

### H5 (18:18) fast recapture, 2k RAD_FOLD=1 (logs/host_h5_2k.log)
Re-capture without warm-up: `_cap_topology` called eagerly for the new edge_index (GPU pack + lazy check), then
capture (keep_graph=True) + instantiate + replay; falls back to warm-up + capture on a capacity re-allocation or a
capture exception. Breakdown at the nbr-list change: prep 5 ms, **capture (host recording) 46 ms**, instantiate 1.3 ms,
replay 9.6 ms -> 1st call 63.1 ms (was 70.6), then 10.5 / 10.4, steady 10.07. Steady graphed 10.16 (9.39 no clone);
ungraphed 19.62 in this run (vs 14.36 in H2: host-bound path is sensitive to CPU load from the other agents on the node).

### H6 (18:18-18:23) batch, non-padded, fast recapture (logs/host_h6_*.log)
| system / fold | ungraphed | graphed gp(data.clone()) | gp(data) | 1st / 2nd / 3rd after nbr change, ungraphed | same, graphed | re-capture breakdown |
|---|---|---|---|---|---|---|
| 16k fold1 | 58.83 | 54.42 | 53.63 | 68.9 / 59.3 / 58.6 | 171.2 / 54.8 / 54.7 | capture 110 ms + replay 54 |
| 2k fold0 | 19.10 | 10.56 | 9.86 | 34.1 / 19.9 / 19.0 | 77.2 / 11.2 / 11.0 | capture 60 + replay 10 |
| 16k fold0 | — | — | 57.24 | 65.3 / 62.0 / 62.1 | crashed (below) | |
Forces graphed vs ungraphed always == the ungraphed run-to-run noise (2k 7.6e-4, 16k 9.9e-4 rel).
16k fold0 crash: that run picked up a half-edited graphed_predict.py (manual capture_begin without the
context manager's empty_cache): `capture_begin(pool=...)` after the pool's last graph was destroyed -> allocator
INTERNAL ASSERT use_count > 0. Fixed: keep the old graph alive until the new capture has begun (its freed blocks are
reused by the new capture; it is never replayed again).

### Edge padding to a fixed E_cap (GraphedPredict(pred, pad=1.02), env GP_PAD for e2e_graph.py) — no re-capture
`graphed_predict.pad_edges(ei, off, N, E_cap)` (sync-free torch ops): node t gets P//N (+1 for t < P%N) self-loop
edges t->t with cell offset (8,8,8) appended right after its own target segment (edge-less nodes: new segments at the
end) -> list stays grouped by target (the fused op's packer needs that; the CH4 lists are grouped but NOT sorted),
real edges keep their relative order (unit-checked). Padding edges have distance >> cutoff: envelope = 0
(torch.where), wigner_inv_envelope = 0, Gaussian basis = 0 -> exact zero contribution and exactly zero position
gradient. Checked at capture: grouping + |shift| > 2 cutoff. Graph key = (N, E_cap, dataset, dtypes); a new
neighbour list with E <= E_cap = pad into the static edge buffers + eager in-place GPU re-pack of the fused op's
topology (`_update_topology`, forced: the padded list is not what the caller's epoch refers to) + replay. E > E_cap
-> E_cap = 1.02 E, re-capture.
Bug found on the way (h7): first padded capture reused the op's topology of the UNPADDED list (same epoch 0 ->
cache hit) -> energy off by 90 eV; fixed by the forced update. (The epoch contract: the caller's epoch describes
the caller's list; GraphedPredict owns the padded list and always forces the rebuild.)

### H8 (18:30) 2k fold1, pad 1.02 (logs/host_h8_2k_pad.log)
ungraphed 15.76 -> **graphed 10.03 (gp(data) 9.45)**, padding costs ~nothing (2 % more edges). Forces rel 7.81e-4 vs
ungraphed (noise 7.68e-4), energy diff 8.2e-3 eV (noise level). **Nbr-list change: 13.1 / 10.3 / 10.3 ms, no
re-capture** (ungraphed 21.4 / 16.7 / 16.3). Perturbed forces vs ungraphed rel 3.18e-4 = ungraphed run-to-run 3.20e-4.

### H9/H10 (18:31-18:40) batch: padded (pad 1.02) 16k fold1, 2k fold0, 16k fold0; non-padded 16k fold1 with the manual capture
(logs/host_h9pad_*.log, host_h10_*.log). TF32 compiled cap+epoch, ms / predict (`--iters 20`):
| system / fold | ungraphed | graphed `gp(data.clone())` | graphed `gp(data)` | after nbr change ungraphed 1st/2nd/3rd | graphed 1st/2nd/3rd | forces graphed vs ungraphed (ungraphed run-to-run) |
|---|---|---|---|---|---|---|
| 2k fold1 pad (H8) | 15.76 | **10.03** | **9.45** | 21.4 / 16.7 / 16.3 | **13.1** / 10.3 / 10.3 | 7.81e-4 (7.68e-4) |
| 2k fold0 pad | 16.25 | 10.56 | 9.91 | 21.8 / 17.5 / 17.5 | **14.3** / 10.8 / 10.8 | 7.56e-4 (7.50e-4) |
| 16k fold1 pad | 58.94 | 55.15 | 54.32 | 61.9 / 59.0 / 59.7 | **59.8** / 55.6 / 55.2 | 9.91e-4 (9.91e-4) |
| 16k fold0 pad | 62.11 | 59.00 | 58.23 | 65.4 / 61.9 / 62.0 | **64.0** / 59.2 / 59.3 | 9.89e-4 (9.98e-4) |
| 16k fold1 no pad (H10) | 58.88 | **54.01** | **53.26** | 61.4 / 57.8 / 57.5 | 81.0 / 54.2 / 54.1 (re-capture) | 9.86e-4 (9.89e-4) |
Peak mem: 2k 7.6 / 11.1 GB, 16k 54.3 (fold1) / 77.6 GB (fold0) — same as ungraphed.
* Padding 2 % costs ~0.7 ms at 16k (more edges), ~0 at 2k. E fluctuates < 1 % between rebuilds -> a smaller
  headroom (1.005-1.01) is enough at 16k.
* Manual capture (no empty_cache): non-padded re-capture at 16k 21.6 ms capture + 1.6 instantiate (was 110 ms), 1st
  call after the change 81 ms (was 171 / 331 with warm-up); at 2k 19.5 ms capture, 1st call 35 ms (H12).
* The ungraphed path is host-bound and varies 14-19 ms at 2k between runs (CPU load from the other agents); graphed
  numbers are stable (9.4-10.6).

### H11-H15 (18:41-18:55) correctness: bitwise checks (logs/host_h1{1..5}_*.log)
* fairchem's run-to-run noise (2k 7.6e-4 rel forces) is atomics (inductor scatter / index_add), not RNG: uma-s-1p2
  uses the quaternion Wigner path (no rand); `SEED=1` changes nothing material.
* `--deterministic` (`torch.use_deterministic_algorithms(True)`, CUBLAS_WORKSPACE_CONFIG=:4096:8) + SEED=1, 2k fold1:
  ungraphed run-to-run **bitwise**; **graphed == ungraphed bitwise** (forces and energy), incl. after the nbr-list change
  (re-capture path); padded: **graphed(padded) == ungraphed(same padded input) bitwise**. Padded vs unpadded input
  (ungraphed): forces 7.8e-4 rel, energy 1.3e-3 eV (6e-10 rel) = fp32 rounding-order change of the deterministic
  index_add over longer segments (zero terms move other terms' grouping), amplified like the atomics noise.
  (Deterministic mode costs ~+7 ms at 2k: sort-based index_put fallbacks — test only.)

### H16 (18:57) where the remaining time goes, graphed 2k pad fold1 (logs/host_h16_2k_prof.log, trace_busy.py)
| trace | GPU ops | span | GPU busy | idle |
|---|---|---|---|---|
| ungraphed predict (profiled) | 643 | 30.6 ms | 9.62 | 21.0 |
| graphed `gp(data.clone())` (profiled) | 609 | 11.4 ms | 9.42 | 2.0 — all large gaps are in the caller's `data.clone()` (validate syncs) + input copies before the replay; gaps < 5 us inside the replay total 0.2 ms |
Unprofiled `gp(data)` = 9.45 ms = GPU busy: **the 2k predict is GPU-bound now** (host gap 4.5 ms -> ~0). cudaGraphLaunch
of the ~600-node graph takes 0.87 ms of host time (overlapped). Further 2k gains must come from GPU work.

### H17 (19:00) 16k fold1, pad 1.005 (logs/host_h17pad005_*.log)
graphed 54.24 / `gp(data)` 53.41 (= non-padded 54.01 / 53.26; pad 1.02 was 55.15 / 54.32); nbr change 59.5 / 54.8 / 54.7.
### H18 (19:03) 2k fold1, pad 1.01, `--grow` (list rebuilt with radius 6.18 A: E 79740 -> 82028 > E_cap 80538)
graphed 9.96 / 9.43; nbr change (E 79210) 13.3 / 10.4 / 10.3; growth -> E_cap 82849, re-capture without warm-up:
38.8 / 10.8 / 10.5 ms (ungraphed 21.1 / 16.4 / 15.2), forces vs ungraphed 3.2e-4 = noise. Not tested: growth beyond the
fused op's own capacity (E > 1.15 x first E -> op re-allocation -> GraphedPredict falls back to warm-up + capture).

## Next steps
1. Wire into Dynamis' MD driver / UMA path: call `gp(data)` directly (no `AtomicData.clone()`: saves its ~10 syncs,
   0.6 ms), bump `set_topology_epoch` at every rebuild, pad ~1.01. Outputs are graph-owned: copy forces out if kept.
2. N changes (distributed MD: halo / migration) are in the key -> re-capture (~20-40 ms without warm-up). For
   per-step N changes pad N as well (ghost atoms far away with no edges; their energy must be masked out of the sum) —
   not done. NCCL halo exchange inside the graph is capturable in principle.
3. Growth beyond the fused op's own capacity (1.15 x first E / N) re-allocates its buffers -> warm-up + capture path
   (untested e2e).
4. 2k is GPU-bound now (9.4 ms busy). The remaining host cost per call is the 0.87 ms cudaGraphLaunch of ~600 nodes
   (overlapped) + input copies; fewer graph nodes would only matter below ~1 ms of GPU work.
5. fairchem's own predict path still has the 25 syncs; `GraphedPredict` only checks the MOLE composition at capture.
