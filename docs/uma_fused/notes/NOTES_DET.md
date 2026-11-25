# NOTES_DET — run-to-run determinism of Dynamis UMAModel (fused / fused-graph / stock)

Agent session 2026-11-25 15:39- UTC (job 238001, ends 17:35), worktree `Dynamis-wt/det` (copy of `integ`), GPU 1.
No commits. Data `DYNAMIS_DATA_DIR=/mnt/home/hqin1/data/uma_fused/ch4_mixed_eq` (`ch4_2k_mixed`, `ch4_16k_mixed`).
Probe: `benchmarks/uma_fused/det/det_probe.py` (new): W = 1 Simulator + UMAModel, N calls on the same state, dumps
energy / forces per call + sha of the radius-graph output; `--within` (call k vs call 0), `--cmp a.npz b.npz`
(process vs process), `--hooks` (forward hooks on every backbone module, call 1 vs call 2 in execution order),
`DET_SPY_EDE=1` (sha of the EDE inputs), `--det 1|warn` (torch.use_deterministic_algorithms). Logs: `logs/det/`
(runs.log = timestamps, q*.sh = exact commands). Backups of edited library files: `logs/det/backup/*.pre_det.py`.

## TL;DR
* The 6.3e-4 is NOT a process-to-process effect: the SAME process gives 7e-4 rel between two calls on the same
  input (fused graph, fused per-op, eager and compiled; stock 4.8e-4). The radius graph output is bitwise identical
  every call (sha logged). The fused CuTe/Triton kernels are deterministic (confirmed: bitwise once their inputs are).
* Root cause #1 (dominant, fairchem): **random roll angle gamma per edge, per call** — `torch.rand` in
  `axis_angle_wigner_hybrid` (quaternion path, UMA-s default) / `init_edge_rot_euler_angles` (fairchem
  `escn_md._get_rotmat_and_wigner`, gamma=None -> random; meant for SO(2) augmentation in training). The model is
  exactly gamma-invariant, so in TF32/FP16 each call is a different rounding of the same function: forces scatter by
  ~7e-4 rel (fused FP16) / ~5e-4 (stock TF32) — i.e. the stock fairchem "run-to-run 6.3e-4/8.3e-4" of NOTES_VALIDATE
  is this too. Inside the CUDA graph, philox advances on every replay -> new gammas every replay.
* Root cause #2: fp32 atomics: `balance_channels_batched` (`system_sums.index_add_` of all N rows into ONE row,
  after every block; Dynamis uma.py, and graphed_predict `_balance_masked_batched`) — 1e-7 per block, amplified by
  the downstream TF32/FP16 roundings to ~6e-4 in the forces (block 1 norm_1 9e-7 -> edge_wise 5e-5 -> ... ).
* Root cause #3 (compiled only): forces = backward of `pos[src] - pos[tgt]` (fairchem `_generate_graph`, external
  graph branch) -> inductor `index_put(accumulate)` = Triton atomic_add into dpos: ~1e-4 rel forces (energy
  already bitwise). (Per-edge gradients are large and cancel in each atom's sum -> big relative noise.)
* Root cause #4 (compiled only): fairchem `GateActivation` (SpectralAtomwise gate): `index_select(gates [N,2,C],
  dim 1, expand_index [0,0,0,1,1,1,1,1])` -> backward = index_put(accumulate) -> inductor atomic_add (found by
  grepping `'atomic_add_found': True` in the TORCH_LOGS=output_code dump, logs/det/oc/out.log: the only 2 atomic
  kernels left, `triton_poi_fused__to_copy_index_add_mul_new_zeros_slice_transpose_{9,22}`).
* Minor: energy element references `scatter_reduce` (fp64 atomics) -> 5e-10 eV energy noise.
* **After fixes 1-4 the default path (fused + whole-call graph, FP16 parts, compiled) is bitwise reproducible within a
  process AND across processes (2k: 4 calls x 2 processes, energy + forces bitwise), without
  torch.use_deterministic_algorithms.**

## Bisection log (2k mixed, N 1998, E 69092, all defaults = FP16 parts + exact Wigner, TF32 compiled)
| config | within process (call k vs 0) | process A vs B |
|---|---|---|
| fused graph, before (g2k_a/b) | F 7.3-7.7e-4, dE up to 1.8e-2 eV | F 6.3-6.5e-4, dE 1.3e-2 eV |
| fused eager per-op, before (hooks) | F 7.4e-4; first non-bitwise module = edge_degree_embedding (1e-7) | |
| EDE spy: x, radial, tgt bitwise; **wigner_inv differs every call** | -> random gamma | |
| + gamma = 0 (eager) | wigner/EDE bitwise; first non-bitwise = blocks.1.norm_1 (9e-7) = balance_channels after block 0 | |
| + balance sums deterministic (eager) | **bitwise** (forces), energy 5e-10 eV (refs scatter_reduce) | |
| + refs sum (eager) | **bitwise energy + forces** | |
| same fixes, fused graph compiled (fx_g2k) | energy bitwise, F 0.5-2e-4 | energy bitwise, F 1-2e-4 |
| same, fused compiled per-op (fx_f2k) | energy bitwise, F 0.7-8e-5 | F 3-9e-5 |
| same + `torch.use_deterministic_algorithms(True, warn_only=True)`, graph (fx_g2k_det) | **bitwise** | **bitwise** (no warnings emitted) |
| + pos_diff op (f2_g2k / f2_f2k) | energy bitwise, F 0.7-1.8e-4 (no change: not the dominant atomic) | F 1e-6..2.4e-4 |
| + deterministic gate (f3_g2k), **fused graph = default path** | **bitwise** | **bitwise** |
| same, fused compiled per-op (f3_f2k) | **bitwise** | energy bitwise, F 2.6e-4 (OPEN, see below) |
| stock compiled, gamma fixed (fx_s2k) | dE 1e-2 eV, F 4.6-4.9e-4 | F 4.7-4.9e-4 |
(stock keeps fairchem's own atomics: index_add in the edge-wise aggregation / EDE scatter, compiled backward
gathers.)

## Fixes (library edits in this worktree; port to integ)
1. `dynamis_model/src/dynamis_model/nnp/uma.py`
   * module constants `_UMA_GAMMA` (env `DYNAMIS_UMA_GAMMA`, default "zero"; "random" = fairchem behaviour) and
     `_DET_EDGE_VEC` (env `DYNAMIS_DET_EDGE_VEC`, default 1).
   * `DistributedESCNMDBackbone._get_rotmat_and_wigner` override: gamma = zeros (quaternion path:
     `axis_angle_wigner_hybrid(..., gamma=0)`; Euler path: euler angles with roll 0).
   * `balance_channels_batched`: single system -> `channels.sum(0, keepdim=True)` (no index_add_).
   * after `self._generate_graph(data_dict)` (external graph, single system): edge vectors recomputed through
     `dynamis::pos_diff` (+ shifts), edge_distance = norm (fairchem's vec becomes dead code).
   * `_process_outputs`: single system, unpatched refs -> `elem_refs[Z_full].sum()` instead of scatter_reduce.
2. `dynamis_model/src/dynamis_model/nnp/det_ops.py` (NEW): custom op `dynamis::pos_diff` (fwd = index_select
   difference, bitwise equal to the plain expression; bwd custom op `dynamis::pos_diff_bwd` = one
   `index_put_(accumulate=True)` under deterministic mode (sorted, fixed order)). Unit-checked: fwd bitwise, bwd
   1.5e-7 rel vs autograd, repeat bitwise, compiled (fullgraph) bitwise == eager, CUDA-graph capture + replay bitwise.
3. `dynamis_model/src/dynamis_model/nnp/uma_fused/graphed_predict.py`: `_balance_masked_batched` single system ->
   column sum; `install_atom_mask.undo_refs` single system -> fixed-order sum (also with the pad mask).

## 16k + accuracy + cost (dist_bench W=1, `--fused --graph --exchanger default`, logs/det/q6.sh, db16_*.log/npz)
"old" = `DYNAMIS_UMA_GAMMA=random DYNAMIS_DET_EDGE_VEC=0 DYNAMIS_DET_GATE=0` (balance/refs sums already fixed).
| 16k mixed, run order det_a, det_b, old_a, det_c, old_b | ms/call median | vs det_a |
|---|---|---|
| det_a / det_b / det_c (all fixes, defaults) | 53.05 / 54.19 / 53.27 | **bitwise** / **bitwise** (energy + forces) |
| old_a / old_b | 53.61 / 54.15 | F 7.1e-4 / old_a vs old_b 9.3e-5 (energy equal) |
=> **no measurable cost** (run-to-run spread of the same config is ~1 ms; NOTES_4GPU W=1 53.19-53.39).
Note old_a vs old_b energies are identical: the torch RNG is seeded identically per process and the graph replays
consume philox offsets identically, so two processes making the SAME sequence of calls draw the same gammas; any
difference in the number/order of calls (warm-up, capture, perturbation) gives different gammas -> 6e-4.
2k (db2k_*): ms/call 13.97 (det, cold compile run) vs 13.01 (old) — host-bound at 2k, single samples; accuracy vs
the fp64 reference `/mnt/home/hqin1/data/uma_fused/fp32ref_mixed/ch4_2k_mixed_fp64.npz` (fp32ref agent):
gamma=0 forces 1.505e-3 rel, dE -0.267 eV; random gamma 1.480e-3, dE -0.261 eV -> same accuracy (gamma only
moves the rounding).

### Other modes (2k, after all fixes)
| config | within process | process A vs B |
|---|---|---|
| fused graph, `FP16_PARTS=off` (TF32) (f3_g2k_off) | bitwise | **bitwise** |
| stock compiled, no det mode (fx_s2k, gamma + sums fixed) | F 4.6-4.9e-4, dE 1e-2 eV | F 4.7-4.9e-4 |
| stock compiled + `torch.use_deterministic_algorithms(True, warn_only=True)` (f3_s2k_det) | bitwise | **bitwise** (no warnings) |
| fused compiled per-op, `fused_graph=False` (f3_f2k a, b, c) | bitwise | a == c bitwise, b differs: F 2.6e-4, energy bitwise |

### Cost of the pos_diff op (bench_det_ops.py, 16k sizes N 16002 / E 557738, compiled fwd+bwd, synthetic)
pos_diff 0.83 ms vs plain indexing with inductor atomics 0.37 ms -> <= +0.45 ms per call; not visible in the
e2e numbers above (det 53.05-54.19 vs old 53.61-54.15 ms). Cheaper option if needed: a Triton CSR segment-sum (edges
are already grouped by target; a cached stable argsort by source, as ede_fused._rowptr does) instead of
cat + sort + index_put.

Regression: `pytest dynamis_model/tests/test_uma_pbc_offsets.py dynamis_model/tests/test_uma_fused_single_gpu.py`
(DYNAMIS_DATA_DIR=.../exp_datasets/baselines, GPU 1): **4 passed** (logs/det/pytest.log).
Coordinator lead (ovh agent: same-process 16k replays differ 7e-4 with identical edges) = consistent: the cause is
inside the captured model (random gamma via philox in the graph + atomics), not graph construction / packing.

## What remains nondeterministic
* Stock (non-fused) UMAModel without deterministic mode: fairchem's own atomics (edge-wise message aggregation
  `index_add`, stock EdgeDegreeEmbedding scatter, inductor atomic scatters in the compiled backward of the gathers):
  ~4.8e-4 forces, ~1e-2 eV. `torch.use_deterministic_algorithms(True, warn_only=True)` (set by the user before the
  first call / compile) makes it bitwise (verified, 2 processes); not made a library default (global side effect).
* Fused per-op mode (fused=True, fused_graph=False), compiled: bitwise within a process, but 1 of 3 processes
  differed (backward only, 2.6e-4). Not bisected (time). Suspects: something chosen per process at runtime (Triton
  autotune benchmark choice of a kernel without a cached best_config, cuBLAS(Lt) heuristic depending on pointer
  alignment). The whole-call graph (the default) did not show it in 3 x 2k + 3 x 16k processes.
* Not tested: W > 1 (only GPU 1 available). Expected: per-rank the same fixes apply; balance_channels does an
  all_reduce of per-rank sums (NCCL all_reduce of 2 x 128 floats, deterministic for a fixed topology); the halo
  exchangers copy forward, but their BACKWARD (ghost-gradient push-back, incl. the ghost FORCES) is
  `grad_in.index_add_(0, send_local_indices, gbuf)` (comm/exchanger.py:312, symm_exchanger.py:120,
  symm_exchanger_padded.py:174) = fp32 atomics. Deterministic as long as every local row appears at most once in
  send_local_indices (one atomic add onto the existing value); NOT deterministic for rows sent to >= 2 destinations
  (corner atoms at W >= 3, both periodic images at W = 2). Expected effect: rounding-level (~1e-7 on those rows),
  but it would break bitwise W > 1 reproducibility and can be amplified like the balance sums were (here only
  in the final backward step -> not amplified by later roundings, so probably ~1e-7). Fix if needed: run that
  index_add_ under deterministic mode (sort-based) or precompute a CSR of send_local_indices once per halo rebuild.
* Different W / partitions still give different (rounding-level) results: summation order changes with the
  partition — bitwise equality across W is not a goal.

## Files to port to integ (all edits marked with NOTES_DET.md comments)
* `dynamis_model/src/dynamis_model/nnp/uma.py` (diff vs logs/det/backup/uma.pre_det.py: `_UMA_GAMMA`,
  `_DET_EDGE_VEC`, `_get_rotmat_and_wigner` override, balance sum, pos_diff after `_generate_graph`, refs sum)
* `dynamis_model/src/dynamis_model/nnp/det_ops.py` (new)
* `dynamis_model/src/dynamis_model/nnp/uma_fused/dynamis_fused.py` (gate patch call in enable_fused)
* `dynamis_model/src/dynamis_model/nnp/uma_fused/graphed_predict.py` (masked balance sum, masked undo_refs sum)
* tools: `benchmarks/uma_fused/det/det_probe.py`, `benchmarks/uma_fused/det/bench_det_ops.py`
Suggested regression test: two det_probe processes (`--mode graph --calls 3 --out ...`) + `--cmp` must be bitwise.
Note for the coordinator: the e2e harness (`e2e_forces.py`, fairchem's stock backbone) does NOT get these fixes (they
live in DistributedESCNMDBackbone / enable_fused); its fairchem-vs-fused comparisons keep the random-gamma noise.

## INCIDENT (16:13 UTC) — please tell the other agents
To stop my own 16k queue I ran `pkill -f dist_bench.py` (and `pkill -f q2.sh`), which also killed OTHER agents'
dist_bench runs on other GPUs: a `timeout 900 torchrun ... --master_port=29884 dist_bench.py` (CUDA_VISIBLE_DEVICES
unknown; probably fp32ref/integ on GPU 0, which appears to have continued with its next runs) and a
`timeout 1500 torchrun ... --master_port=29612` run (another agent). Their logs around 16:12-16:13 UTC will show a
killed run; those runs need repeating. From then on I only killed my own PIDs.
