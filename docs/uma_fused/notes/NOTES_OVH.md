# NOTES_OVH — per-call overhead of the fused UMAModel path (W = 1), skin neighbour list

ovh agent, 2026-11-25 15:40- UTC (job 238001 ends 17:35), worktree `/mnt/home/hqin1/git/Dynamis-wt/ovh` (copy of integ),
GPU 3 (`source wt_env.sh`; timing runs under `flock /mnt/home/hqin1/data/uma_fused/gpu3.lock`). No commits.
Logs + batch scripts: `logs/ovh/` (runs.log = timestamps). Backups of every edited library file: `logs/ovh/backup/*.pre_ovh.py`.

## 1. Data vs overhead (canonical e2e harness, RAD_FOLD=1, --compile --graph cap --epoch --whole-graph, iters 20)
| system | N | E (cutoff 6) | fairchem compiled | e2e fused whole-graph | first predict after nbr-list change (perturb 0.05) |
|---|---|---|---|---|---|
| ch4_16k_mixed (ch4_mixed_eq) | 16002 | 557,738 | 117.01 ms | **45.44 ms** | 50.9 ms (then 45.3) |
| ch4_16k_splited (baselines) | 16002 | 580,148 | 120.99 ms | **46.85 ms** | 52.2 ms (then 47.2) |
(logs/ovh/e2e_ch4_16k_{mixed,splited}.log; forces vs fairchem 1.49e-3 / 1.40e-3, perturbed 4.7e-4 / 4.5e-4.)
=> the mixed data is NOT slower: 3.9 % fewer edges, 3 % faster. The ~53 ms of UMAModel (NOTES_4GPU) vs 45.4 ms on the
same system is per-call overhead of the Dynamis call path (~8 ms). Note the e2e "steady" number never rebuilds the
neighbour list (fixed epoch); its first call after a nbr-list change costs +5.5 ms (pad_edges + GPU re-pack + syncs).

## 2. Where the time goes (UMAModel.__call__, fused + whole-call graph, W = 1, before any change)
`benchmarks/uma_fused/ovh_bench.py` (new): host-time wrappers around every stage (pass 1: no extra sync; pass 2: sync
before/after each stage = stage cost serialised), torch.profiler trace (eager vs graph-launched GPU kernels).
logs/ovh/b1_base16k.log, b2_2k.log, trace_base16k.json.
| ms per call | 16k mixed (E 557.7k) | 2k mixed (E 69.1k) |
|---|---|---|
| UMAModel.__call__ (median of 30, synced per call) | **54.2** (53.4-59.7 between reps) | **12.5-13.1** |
| graph.replay alone (= e2e harness number) | 45.4 | 7.34 |
| radius_graph_pbc_cuda (incl. its host syncs) | 2.2 | 1.5 |
| graphed_predict.pad_edges (≈25 small kernels) | 1.18 | 0.95 |
| _update_topology (GPU tile re-pack + eager capacity-check sync) | **3.1** | 1.25 |
| AtomicData() (validate: 3 syncs + asserts) | 0.42 | 0.38 |
| FeaturePushToExchange x3 + dummy backward (identity at W = 1) | 0.38 + 0.34 | 0.22 + 0.23 |
| rest (static-buffer copies, eval/flags, output scaling) | ~0.4 | ~0.3 |
GPU (trace, 16k, 3 calls): graph kernels 45.9 ms/call, eager kernels 3.7 ms/call, of which **one kernel = 2.03 ms: the
tile packer's `greedy` (single CTA, warp 0 runs the whole greedy sequentially over ~4.6k tiles)**; radix sorts (CSR
for the backward, 2 argsorts) 0.32, scatter/gather 0.27+0.16, radius graph kernels 0.2. GPU busy 148.8 of 176.9 ms
span for 3 calls (idle = host gaps between stages).
=> overhead 16k ≈ 8.8 ms = packer 2.0 GPU + radius graph 2.2 + pad 1.2 + rest of the re-pack 1.1 + shell/syncs ~2.

## 3. Changes (all minimal, env-switchable; backups in logs/ovh/backup/*.pre_ovh.py)
| # | file | change | env (default) |
|---|---|---|---|
| C1 | uma_fused/gpu_pack.py | **chunked greedy tile packer**: segments cut into chunks of 1024, one warp per chunk runs the same greedy (window inside the chunk), `tiles_gather` concatenates; 16k pack 2.23 -> 0.30 ms, tiles 4608 -> 4606 (mixed) / 4842 -> 4850 (+0.17 %, splited); all packings validated (every edge once, slot/node consistent; `benchmarks/uma_fused/test_pack_chunk.py`) | DYNAMIS_UMA_PACK_CHUNK (1024; 0 = old single-warp kernel) |
| C2 | uma.py `__call__` | W = 1 + fused_graph: skip the 2 FeaturePushToExchange (identity at one rank) and the dummy-backward force pull | DYNAMIS_W1_SHORTCUT (1) |
| C3 | uma.py `__call__` | fused_graph: AtomicData built without validate() (3 syncs + asserts; 0.42 -> 0.07 ms); `num_systems = 1` instead of `batch.max().item()` (sync) | DYNAMIS_FAST_ATOMICDATA (1) |
| C4 | uma_fused/dynamis_fused.py `SkinNeighborList`, uma.py, graphed_predict.py (`prepadded` path) | **Verlet skin list** (W = 1, whole-call graph): candidates at cutoff+skin rebuilt only when max minimum-image displacement > skin/2 (or cell / N changed); per call a device-only compaction into the fixed-capacity padded list (grouped by target, padding self-loops like pad_edges, wrap-corrected cell offsets), one 3-scalar host read. `test_skin_nl.py`: edge set == radius_graph_pbc_cuda at the cutoff (12 moves incl. wraps, 6 rebuilds): ALL OK | DYNAMIS_UMA_SKIN (0 = off; 0.5 A tested) |
| C5 | dynamis_fused.py `SkinNeighborList.fast_call`, uma.py | skin fast path: candidates in fixed-capacity buffers -> measure + compaction (straight into the whole-call graph's static edge buffers) + fused-op tile re-pack + pinned D2H of the flags captured as a small "prep" CUDA graph; per call = pos copy + prep replay + 1 sync + main replay; any rebuild / E or tile overflow -> eager path | DYNAMIS_UMA_SKIN_GRAPH (1, only with SKIN > 0) |

### Results C1-C3 (+C4 eager) — logs/ovh/b3_{16k,2k}.log, same process (exact list = skin 0, then skin 0.5)
| ms per UMAModel.__call__ | 16k mixed | 2k mixed |
|---|---|---|
| before (b1/b2) | 54.2 | 12.5-13.1 |
| C1-C3, exact list per call | **50.1-50.3** | **11.7-12.2** |
| C1-C4 (skin 0.5, eager compaction) | 50.0-50.2 | 11.5-12.1 |
| graph.replay alone | 45.45 | 7.36 |
Sections after C1-C3 (16k): radius graph 1.9, pad_edges 1.1, _update_topology 1.4 (was 3.1), AtomicData 0.07; GPU eager
kernels 1.78 ms/call (was 3.7; trace_new16k.json), 329 eager GPU ops/call -> the rest is host launch overhead.
The eager skin path (C4) saves only ~0.2 ms: it replaces 2 syncs + radius graph + pad_edges by ~190 eager ops/call
(eager GPU 1.09 ms/call, trace_new16k_skin.json) -> host-launch-bound -> C5.
Accuracy (same process, same state; forces rel = ||dF|| / ||F||): C1-C3 vs old code 7.2e-4 (16k) / 7.3e-4 (2k);
skin vs exact 7.0e-4 / 6.9e-4; run-to-run of the SAME code in the same process 7.0-7.8e-4 -> no change beyond the
existing run-to-run non-determinism (see open items). Energy diffs <= 2e-4 internal units (x 1/9.65e-3 -> <= 0.02 eV of |E| 1.65e7 eV; run-to-run level).
NVE 2k (2000 steps, dt 0.5 fs, Verlet, 298 K MB start, b2_nve2k_*): skin 0.5 (eager): drift +0.021 eV, slope +0.0012
eV/1000 st, detrended std 0.0222, max-min 0.132, step 11.75 ms; exact list (C1-C3): +0.005 / +0.0025 / 0.0231 / 0.117,
step 12.14 ms -> equivalent energy conservation.

### Results C5 (skin fast path, prep graph) — logs/ovh/b4_{2k,16k}.log, b4_nve2k_fast.log, b3_nve16k_*.log
Fast-path rebuilds happen in place (radius graph at cutoff+skin into the same candidate buffers, prep replayed again):
no eager fallback in MD unless the candidate / E / tile capacity is outgrown.
| ms per UMAModel.__call__ (same state, median of 30) | 16k mixed | 2k mixed |
|---|---|---|
| before (b1/b2) | 54.2 | 12.5-13.1 |
| C1-C3 exact list (same process) | 49.9-50.6 | 11.7-12.0 |
| **C1-C5, skin 0.5 fast path** | **47.0-47.1** | **8.40-8.53** |
| graph.replay alone (= e2e harness steady number) | 45.4-45.6 | 7.36-7.45 |
| GPU busy / wall (trace, 3 calls) | 46.7 of 47.4 ms per call (eager GPU 0.01 ms, 6 ops) | 7.87 of 8.6 |
=> remaining overhead = the prep graph's GPU work (16k ~1.2 ms: compaction of 710k candidates + tile re-pack incl.
2 CSR argsorts; 2k ~0.5 ms) + ~0.3 ms host; the call is now GPU-bound.
Accuracy (same process): skin fast vs exact forces 7.2e-4 (16k) / 7.1e-4 (2k) = the run-to-run level (7.0-7.2e-4).
| NVE (dt 0.5 fs, Verlet, 298 K MB start) | step median / mean ms | Etot drift / slope per 1000 st / detrended std / max-min (eV) | nbr stats |
|---|---|---|---|
| 2k exact (C1-C3), 2000 st | 12.14 / 12.26 | +0.005 / +0.0025 / 0.0231 / 0.117 | — |
| 2k skin 0.5 eager (C4), 2000 st | 10.89 / 11.26 | -0.023 / -0.0107 / 0.0215 / 0.119 | 228 builds |
| **2k skin 0.5 fast (C5), 2000 st** | **8.38 / 8.74** | +0.015 / +0.0055 / 0.0220 / 0.118 | 228 builds (227 in place), 0 fallbacks |
| 16k exact (C1-C3), 400 st | 50.76 / 50.81 | -0.010 / +0.13 / 0.062 / 0.273 | — |
| 16k skin 0.5 fast (C5, before in-place rebuild), 400 st | 47.15 / 48.14 | -0.049 / +0.19 / 0.070 / 0.275 | 51 builds = 50 eager fallbacks |
| 16k skin 0.5 fast (in-place rebuild), 400 st | 47.23 / 47.91 | -0.075 / +0.076 / 0.064 / 0.259 | 51 builds (50 in place), 0 fallbacks |
| 16k skin 1.0 fast, 400 st | 47.21 / **47.58** | -0.030 / +0.154 / 0.060 / 0.277 | 24 builds, 0 fallbacks |
| 2k skin 0.3 fast, 2000 st | 8.54 / 9.13 | +0.016 / +0.0026 / 0.0222 / 0.125 | 383 builds |
| 2k skin 1.0 fast, 2000 st | 8.43 / **8.63** | +0.016 / -0.0015 / 0.0213 / 0.104 | 102 builds |
| 2k skin 0.5 fast, **8000 st** | 8.28 / 8.67 | +0.031 / +0.0031 / 0.0218 / 0.142 | 912 builds, 1 E_cap growth (1 fallback + re-capture, 38 ms) |
| 2k exact (C1-C3), **8000 st** | 12.28 / 12.36 | +0.014 / +0.0054 / 0.0225 / 0.143 | (1 E_cap re-capture) |
(logs/ovh/b5_*.log; |Etot| 2k 2.06e6 eV, 16k 1.65e7 eV.) Same start (positions + MB seed): Epot skin - exact stays within
+-0.026 eV over the first 1000 steps (step-0 difference 0.008 eV = run-to-run non-determinism), then the trajectories
decorrelate (chaos), Etot difference stays <= 0.08 eV. => skin list energy conservation == exact list.
Skin choice: 1.0 A is slightly best (16k mean 47.6 vs 47.9 at 0.5; 2k 8.63 vs 8.74); rebuild every ~17-20 steps at
1.0 (H atoms), ~8-9 at 0.5, ~5 at 0.3. Candidate compaction cost grows with (rc+skin)^3 but is inside the prep graph.

## 4. Summary of per-call times (UMAModel.__call__, W = 1, mixed data)
| ms | 2k | 16k |
|---|---|---|
| before (integ) | 12.5-13.1 | 53.4-54.2 (NOTES_4GPU 53.2) |
| C1-C3 (default ON, exact neighbour list every call) | 11.7-12.2 | 49.9-50.6 |
| + DYNAMIS_UMA_SKIN=0.5 (C4+C5 fast path), same-state bench | 8.40-8.53 | 47.0-47.1 |
| MD step mean incl. rebuilds (skin 1.0 / 0.5) | 8.63 / 8.74 | 47.58 / 47.91 |
| graph replay alone (e2e harness steady) | 7.36 | 45.4 |
| e2e harness (fairchem backbone, splited data / mixed) | 9.0 (splited) | 46.85 / 45.44 |

## Open items / notes for the coordinator
1. Porting: files touched = uma.py (C2, C3, C4/C5 wiring), uma_fused/dynamis_fused.py (SkinNeighborList appended),
   uma_fused/graphed_predict.py (`prepadded` branch in GraphedPredict.__call__, 2 hunks), uma_fused/gpu_pack.py (chunked
   kernels + PACK_CHUNK). `diff -u logs/ovh/backup/<f>.pre_ovh.py <f>` shows every hunk. New: benchmarks/uma_fused/
   {ovh_bench.py, test_skin_nl.py, test_pack_chunk.py}.
2. Skin list is opt-in (`DYNAMIS_UMA_SKIN=<A>`, recommend 1.0) and only active for W = 1 + fused_graph; W > 1 keeps
   the per-call radius graph (a per-rank skin list would need the halo ghosts to be skin-aware: ghost set chosen with
   cutoff + skin and positions of ghosts refreshed every step — the exchange already does the latter).
   C1 (chunked packer) and C3 also act at W > 1 (not re-tested multi-GPU here: only GPU 3 available).
3. Fast-path guards: rebuild in place only if the atom types are unchanged (else eager path: a repartition that
   re-orders atoms reloads every static input); `_buffers_epoch` / atom-count change -> eager path; cell change ->
   eager path; E > E_cap / tile overflow / bad degree -> eager path (re-capture). Prep graph re-captured when the
   whole-call graph or the op capacity is re-created (prep_captures stat).
4. The whole fused path is NOT run-to-run deterministic even in one process at fixed input: forces differ 7.0-7.8e-4
   rel between two consecutive calls on the same state (with or without any ovh change, also with the skin list whose
   edge list is bitwise identical across calls) -> the non-determinism is inside the captured graph (atomics in
   index_add / scatter of compiled fairchem parts or the force backward), not the neighbour list. (NOTES_4GPU open 2.)
5. Remaining per-call overhead with the fast path is the prep graph's GPU work (16k ~1.2 ms, 2k ~0.5 ms: candidate
   compaction + tile re-pack incl. 2 CSR argsorts). Could be cut by re-packing tiles only at rebuilds (keep a candidate
   tile layout and mask) — costs edge work, not obviously a win.

## Tests (logs/ovh/b6_*.log, DYNAMIS_DATA_DIR = exp_datasets/baselines)
* `pytest dynamis_model/tests/test_uma_fused_single_gpu.py dynamis_model/tests/test_uma_pbc_offsets.py` (defaults: C1-C3
  on, skin off): **4 passed**. `DYNAMIS_UMA_SKIN=0.5 pytest .../test_uma_fused_single_gpu.py` (C4+C5 incl. 30 Verlet
  steps through Simulator): **1 passed**.
* `test_skin_nl.py` ALL OK; `test_pack_chunk.py` all packings valid (2k / 16k mixed / 16k splited, chunks 128-2048).
* Note: `benchmarks/uma_fused/test_gpu_pack.py` compares against the host packer bit-for-bit -> run it with
  `DYNAMIS_UMA_PACK_CHUNK=0` (the chunked packer differs at chunk boundaries by design).
Session end 16:27 UTC. GPU 3 idle.
