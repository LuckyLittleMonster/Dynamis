# NOTES_VALIDATE — re-validation after the UMA cell-offset sign fix (validation agent, 2026-11-25 01:23-02:00 UTC)

Worktree `Dynamis-wt/integ`, GPUs 0 and 3 (`source wt_env_v.sh`), no commits, no library edits.
All logs: `logs/val/` (`g0_*` / `g3_*` / `eq_*` / `e2e_solo_*` = sequential queues of `run_val.sh <gpu> <tag> "<cmd>"...`).
CH4 2k = `ch4_2k_splited` (N 1998, 79,740 edges), 16k = `ch4_16k_splited` (N 16002, 580,148 edges); TF32 compiled unless
noted; `DYNAMIS_DATA_DIR=/mnt/home/hqin1/git/Dynamis/experiments/exp_datasets/baselines`.

## TL;DR
* The fix (`cell_offsets`, not `-cell_offsets`, in UMAModel.__call__) is right: Dynamis UMAModel (stock, eager TF32)
  == fairchem's own predict with its own on-the-fly PBC graph: energy diff 0.009 eV (4.5e-9 rel), forces rel 6.5e-4
  (= TF32 run-to-run noise); a 200-step NVE with fairchem-native forces reproduces Dynamis' temperature trace to 0.02 K.
  Old sign on the same structure: forces rel 8.5e-3, max 0.10 eV/A (raw xyz has only ~310 periodic edges; after a
  rigid translation + wrap: dE 208-337 eV, forces rel 0.53-0.62, edges up to 106.7 A).
* New pytest `dynamis_model/tests/test_uma_pbc_offsets.py`: 3 passed (49.5 s on GPU 3). Negative control (old sign
  re-introduced by monkeypatch) fails both (a) and (b) for stock and fused.
* Distributed (W=2, ghost atoms) uses the same fixed code: Dynamis-built graph vs fairchem-native, energy rel 1e-9,
  forces rel 9.0e-6 (FP32); old sign: energy off by 35.9 eV. NOTE: the repo's `test_uma_model.py` does NOT test the
  Dynamis-built graph (default settings -> fairchem regenerates the graph, see 4.).
* Fused vs stock and timings unchanged by the fix (same edge count); NVE energy conservation same as before; the
  heating 288 -> ~420 K in the NVE-from-xyz runs is physical (unrelaxed UFF xyz; fairchem-native shows the same);
  after 1 ps of 298 K velocity rescaling, NVE stays at 298-312 K (mean 301-303 K) for stock / fused / fused-graph.

## 1. Regression tests — `dynamis_model/tests/test_uma_pbc_offsets.py` (new)
`DYNAMIS_DATA_DIR=... python -m pytest dynamis_model/tests/test_uma_pbc_offsets.py -s` (log `logs/val/pytest_1.log`)
* `test_radius_graph_offsets_convention` (CUDA only, model-free): 600 random atoms in a 14 A box, graph built exactly as
  UMAModel.__call__ does; all edge vectors `pos[e0]-pos[e1]+off@cell` <= 6 A (+1e-4); sensitivity control inside the
  test: with `-off` every periodic edge is > 6 A (passing assertion, not a failing test).
* `test_uma_translation_invariance[stock|fused]` (CH4 2k, eager TF32, W=1 Simulator, fused needs sm_100): captures
  `edge_distance` from the backbone's `_generate_graph` (monkeypatched on DistributedESCNMDBackbone) -> max 6.000 A on
  every call; rigid translations (1.7,-3.1,5.3) and (L/2+0.37, L/3, -L/5), atoms wrapped back into the cell:
  | | E (shift 0) eV | dE shift 1 / 2 | forces rel shift 1 / 2 |
  |---|---|---|---|
  | stock | -2060595.0118 | -0.0132 / +0.0037 eV (<= 6.4e-9 rel) | 6.53e-4 / 6.47e-4 |
  | fused (per-op) | -2060595.1449 | +0.0078 / +0.0081 eV | 8.01e-4 / 7.64e-4 |
  Thresholds: energy rel < 1e-6 (~2 eV), forces rel < 5e-3, edges <= cutoff + 1e-4.
* (c) Negative control `benchmarks/uma_fused/validate/neg_control_sign.py stock|fused` (wraps radius_graph_pbc_cuda in
  dynamis_model.nnp.uma to negate offsets, runs the test; logs `neg_stock.log`, `neg_fused.log`): FAILS as expected —
  max edge length 106.7 / 105.1 / 105.1 A; E(shift 0) -2060075.94 (519 eV above the correct value), dE -337.4 / -208.1
  eV (1.6e-4 / 1.0e-4 rel: a 1e-5 rel threshold would also catch it), forces rel 0.53 / 0.62. Fused identical
  (-2060076.06, dE -337.41 / -208.09). Not kept as a test.

## 2. Re-validation in Dynamis (single GPU, TF32 compiled, `benchmarks/uma_fused/dynamis_md.py`)
Fused vs stock (`--compare --bench 20 [--graph]`; logs g0_4, g0_5, g3_3, g3_4):
| | 2k per-op | 2k graph | 16k per-op | 16k graph |
|---|---|---|---|---|
| E diff vs stock | 0.128 eV (6.2e-8) | 0.115 eV (5.6e-8) | 1.09 eV (6.6e-8) | 1.20 eV (7.3e-8) |
| forces rel / max abs (eV/A) | 8.19e-4 / 4.5e-3 | 8.20e-4 / 4.3e-3 | 1.04e-3 / 5.0e-3 | 1.04e-3 / 5.1e-3 |
| run-to-run stock / fused | 6.45e-4 / 7.67e-4 | 6.47e-4 / 7.88e-4 | 8.30e-4 / 9.97e-4 | 8.30e-4 / 1.00e-3 |
| UMAModel.__call__ stock / fused ms | 25.27 / 20.83 | 25.02 / **14.04** | 125.79 / 60.46 | 125.15 / **57.71** |
| Simulator.step stock / fused ms | 25.53 / 26.12* | 23.88 / **13.62** | 125.94 / 60.19 | 124.43 / **56.66** |
Same as integ-a's pre-fix numbers (2k graph 13.0-14.2 / 13.6; 16k per-op 58.4, graph 55.9 / 55.4) within noise.
*2k per-op Simulator.step is host-bound and ran while GPU 3 compiled/benchmarked 16k (CPU contention); integ-a: 23.5.

NVE from the xyz, Verlet 0.5 fs, 2000 steps, 298 K MB start (seed 1234; protocol of integ-a I3/I10/I12;
`--md stock|fused-graph|fused --steps 2000 --out logs/val/md2k_*.npz`, logs g0_1..3):
| 2k | stock | fused per-op | fused graph |
|---|---|---|---|
| Etot drift end-start | +0.120 eV | +0.065 eV | +0.064 eV |
| slope eV/1000 steps | +0.008 | -0.006 | -0.012 |
| Etot std (detrended) / max-min | 0.040 (0.040) / 0.27 | 0.044 (0.044) / 0.29 | 0.046 (0.045) / 0.28 |
| T start -> 50 fs -> 100 fs -> end; mean | 288.7 -> 363.2 -> 382.9 -> 422.2; 399.8 | same to 0.1 K until 500 fs -> 420.7; 399.1 | same -> 416.0; 399.5 |
| step ms median / p99 | 24.03 / 25.6 | 23.56 / 28.9 | **13.43** / 14.5 |
| re-captures / recompiles | dynamo 29 -> 29 | gen 0, 29 -> 29 | 1 capture total, 30 -> 30 |
Before the fix (integ-a I3/I5): T 288 -> ~508 K, mean 438.5-439.3 K. Now ~420 K: the remaining rise is PHYSICAL, not
geometry: the CH4/O2 xyz is UFF-built, not relaxed with UMA (Epot drops ~19 eV in the first 50 fs, ~33 eV over 1 ps).
Proof: `benchmarks/uma_fused/validate/dynamis_vs_fairchem.py` (log dvf_2k.log) runs velocity Verlet with
fairchem-native forces (own otf PBC graph, eager TF32) from the same velocities: T trace = Dynamis stock to <= 0.02 K
over 200 steps (261.3, 324.4, 310.6, ... 363.2 K at 50 fs), Etot drift +0.035 eV.
(With the fused-graph run, no whole-graph re-capture any more: the old geometry's heat-up grew E past E_cap twice.)

NVE after a 298 K pre-equilibration (`benchmarks/uma_fused/validate/nve_equil.py stock|fused-graph|fused`: 2000 steps
with velocity rescaling to 298 K every 10 steps, then 2000 steps plain NVE; logs eq_1..3, `logs/val/nve_eq_*.npz`):
| 2k, NVE 2000 steps after eq | stock | fused graph | fused per-op |
|---|---|---|---|
| Etot drift / slope (eV/1000 st) | -0.021 / +0.000 | -0.021 / -0.008 | -0.008 / -0.007 |
| Etot std (detrended) / max-min | 0.017 (0.017) / 0.096 | 0.020 (0.019) / 0.108 | 0.019 (0.018) / 0.118 |
| T mean / std / min-max | 303.2 / 3.6 / 295-311 K | 301.3 / 4.9 / 291-312 K | 303.0 / 4.9 / 291-316 K |
| T first 100 fs -> last 100 fs | 298.3 -> 301.9 | 294.8 -> 308.1 | 294.2 -> 306.7 |
| Epot slope eV/1000 st | -0.48 | -1.34 | -1.68 |
=> T stays near 298 K (slow residual relaxation, ~+5 K/ps; mts saw a similar slow rise from O2 association, spin=1
artefact). Etot |E| 2.06e6 eV: fluctuation ~1e-8 rel, fused = stock.

## 3. e2e harness (fairchem stock backbone vs fused, `e2e_forces.py --compile --graph cap --epoch --iters 20
`--perturb 0.05 --whole-graph`, RAD_FOLD=1; logs g3_1, g3_2 (concurrent with GPU-0 MD), e2e_solo_1/2 (alone))
| | fairchem ms | fused ms | speedup | E diff | forces rel / max abs | perturbed forces rel |
|---|---|---|---|---|---|---|
| 2k | 23.10 (steady 22.07) | 9.12 (9.03) | 2.53x | 0.105 eV (5.1e-8) | 8.25e-4 / 4.5e-3 | 3.59e-4 |
| 16k | 121.00 (120.79) | 49.01 (48.98) | 2.47x | 1.17 eV (7.1e-8) | 1.05e-3 / 4.8e-3 | 3.51e-4 |
Pre-fix (NOTES_INTEG 23:15): 2k 9.03 / 21.6, 16k 48.9 / 120.2 -> unchanged. fairchem run-to-run forces 6.3e-4 / 8.3e-4.
Solo re-run (nothing else on the node's GPUs 0/3): 2k fairchem 21.99 (steady 22.03) / fused 9.11 (9.10) ms, E diff
0.117 eV (5.7e-8), forces rel 8.32e-4 (max 4.5e-3), perturbed 3.58e-4; 16k fairchem 120.74 (120.61) / fused 49.07
(48.81) ms, E diff 1.17 eV (7.1e-8), forces rel 1.05e-3 (max 4.6e-3), perturbed 3.48e-4. Forces not bitwise
run-to-run (as before: fairchem's own non-fused ops; fairchem itself 6.3e-4 / 8.3e-4 run-to-run).
Note the e2e harness compares fairchem vs fused on the SAME externally built graph, so it cannot detect the sign
(it agreed equally well before the fix); the sign is covered by sections 1, 2 (fairchem-native) and 4.

## 4. Other places that build UMA graphs / offsets; distributed path
* Fixed in this worktree (coordinator): uma.py, tests/test_uma_model.py, benchmarks/profile_uma_breakdown.py,
  uma_fused/{e2e_forces, e2e_graph, npad_seq}.py. Remaining users of radius_graph_pbc_cuda offsets in `integ`: none with
  the wrong sign. `mace.py` (`-off`, vec = pos[recv]-pos[send]+shift) and `orb.py` (pos[e1]-pos[e0]-off@cell) negate
  for their own conventions (coordinator verified; not re-tested here). `dist_bench.py` goes through UMAModel.__call__.
  `bench_uma_precision.py` (main checkout) uses fairchem's own graph (from_ase, otf) -> fine.
  `dynamis_state/dist_graph_builder.py` returns `cell_shifts` ("shift applied to src") but nothing in dynamis_model /
  dynamis consumes it yet: whoever wires it into UMA must check the sign (vec = pos[src] - pos[tgt] + shift @ cell).
* STILL WRONG elsewhere: the main checkout `/mnt/home/hqin1/git/Dynamis` (branch explore/nnp-quantization) still has
  `-cell_offsets` in `dynamis_model/src/dynamis_model/nnp/uma.py:947`, `dynamis_model/tests/test_uma_model.py:155`,
  `benchmarks/profile_uma_breakdown.py:139`; also the older worktrees (int2, integ-a, integ-b, ... and the
  `.uma_pre_integ_{a,b}_backup.py` copies here) — anything measured physically with them is wrong.
* Distributed path: UMAModel.__call__ builds ONE radius_graph_pbc_cuda graph over local + ghost positions (ghosts come
  from FeaturePushToExchange, same cell), passes `cell_offsets` unchanged; integ-b's ghost-target pre-filter applies the
  same mask to edge_index and cell_offsets, and the backbone's own mask filter masks graph_dict["cell_offsets"] too
  (edge vectors are computed before it). So ghosts use the same fixed code. Verified on GPUs 0+3, W=2:
  - repo test `dynamis_model/tests/test_uma_model.py` (torchrun 2): passes (E -1858.7004 both, max force diff 0.000000)
    BUT it is insensitive to the sign: UMAModel's default InferenceSettings have external_graph_gen=False, so fairchem
    regenerates the graph itself and ignores the offsets UMAModel builds (log dist_parity.log). Worth fixing in the test
    (pass `inference_settings=InferenceSettings(external_graph_gen=True)` to the dist model).
  - validation copy `benchmarks/uma_fused/validate/test_dist_parity_extgraph.py` (dist model with external_graph_gen=True,
    reference = fairchem defaults = own otf graph; FP32): energy -1858.700357 vs -1858.7004 (amu units, rel 1e-9),
    forces rel 9.0e-6 (max diff 1.0e-5, |F| max 0.78; needs atol 5e-5 instead of 5e-6 because the edge order differs
    from fairchem's otf graph). With `NEG_SIGN=1` (old sign): energy -1858.354 -> 35.9 eV off, fails (dist_ext_neg.log).

## Files added (no library edits)
* `dynamis_model/tests/test_uma_pbc_offsets.py` (pytest, 3 tests)
* `benchmarks/uma_fused/validate/`: `neg_control_sign.py`, `dynamis_vs_fairchem.py`, `nve_equil.py`,
  `test_dist_parity_extgraph.py` (torchrun copy of test_uma_model.py)
* `run_val.sh` (sequential runs under the gpu<N>.lock)
