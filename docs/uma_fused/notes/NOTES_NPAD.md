# NOTES_NPAD — atom-count padding (N -> N_cap) of the whole-predict CUDA graph

npad agent, 2026-11-24 19:51- UTC, worktree `/mnt/home/hqin1/git/Dynamis-wt/npad` (copy of int2), GPU 0, no commits.
`source /mnt/home/hqin1/git/Dynamis-wt/npad/wt_env.sh`; timing under `flock /mnt/home/hqin1/data/uma_fused/gpu0.lock`.

## TL;DR (20:35)
* `GraphedPredict(pred, pad=1.01, pad_atoms=1.02)` (graphed_predict.py; e2e flag `--pad-atoms`): N padded to N_cap with
  ghost atoms, E_cap = pad * E * N_cap / N + ghosts. Atom-count AND neighbour-list changes replay the same graph; re-capture
  only when N > N_cap or E > E_cap (capacities regrow, re-capture 23-52 ms without warm-up).
* Ghosts: Z=1, pos 0, batch 0, only their own far self-loop padding edges; energy head, balance_channels (charge
  channels) and element-reference undo are masked; natoms = real N; forces returned [:N]. Proven inert: changing all
  ghost rows (Z, positions) leaves real forces/energy BITWISE unchanged (2k and 16k, deterministic); ghost forces == 0.
* Padded vs unpadded: forces 4-5e-4 rel, energy ~1e-9 rel (deterministic mode) = rounding order (not bitwise).
* Sequences (2k: 10 systems N 1890-1998; 16k: 6 systems N 15597-16002): no re-capture inside N_cap, 1st predict after a
  change 12-13 ms (2k) / 55.6-57.1 ms (16k), steady 8.8-9.2 / 50.8-52.1 ms (`gp(d)`); forces vs fairchem 8.1-8.5e-4 /
  0.98-1.05e-3 (= usual).
* Canonical e2e unchanged: 2k 9.75 ms, 16k 52.15 ms. With atom padding: 1.02 -> 10.16 / 53.32; 1.01 (+ `--pad 1.005`)
  -> 9.95 / 52.64.
* Commands: `RAD_FOLD=1 DYNAMIS_DATA_DIR=... python benchmarks/uma_fused/npad_seq.py --system ch4_2k_splited
  [--deterministic] [--seq 10,7,12,0] [--no-fairchem]`; e2e: canonical command + `--pad-atoms 1.02`.

## Goal
Atoms entering / leaving (distributed-MD partitions, halo size changes) must not trigger a re-capture / recompile:
pad N to N_cap like E is padded to E_cap (NOTES_HOST). Ghost atoms contribute exactly nothing.

## Design (graphed_predict.py; backup of the previous version `.graphed_predict_pre_npad_backup.py`)
* `GraphedPredict(pred, pad=1.01, pad_atoms=1.02)`: N_cap = 1.02 N (first call / growth), E_cap = 1.01 E * N_cap / N + ghosts + 1
  (re-sized only when E + (N_cap - N) > E_cap). Key = (N_cap, E_cap, ...): N <= N_cap and E fits -> replay.
* Ghost atoms = rows N..N_cap-1 of every per-atom tensor (pos 0, Z = 1 (H), batch 0, fixed/tags 0); natoms stays = N.
* Edges: `pad_edges(..., lo=N)` puts the padding self-loops (cell offset 8,8,8 -> envelope 0) on the ghosts first
  (<= 64 per ghost: GPU packer keeps segment lengths in uint8), the rest spread over all nodes. Real atoms therefore
  keep exactly their own edge segments in their original order; ghosts have no edge to/from a real atom.
* Per-system sums masked (`install_atom_mask(pred)`, mask = static [N_cap] buffer, set only inside GraphedPredict._body):
  - energy head: `MLP_EFS_Head.energy_block` wrapped: per-atom energy * mask (eager, inside compute_energy)
  - `balance_channels` (uma-s-1p2: charge channels 0:3, spin none): per-system channel sums over real atoms only,
    divided by natoms = real N (fairchem `balance_channels_batched` + mask)
  - element references `undo_refs`: ghost refs = 0 exactly (torch.where; elem_refs[0] = -1.4e-16, so Z=0 is not 0)
  - checked per-node only / unaffected: atom + csd (charge/spin/dataset) embedding (per system, gathered by batch),
    RMSNorm (mean over l and channels of one node, incl. the degree-balance weights), FFN, edge-degree embedding
    (scatter over edges: ghosts' edges are exact zeros), fused edge op (per edge / per node).
  - MOLE: merged once at lazy init on the real system; fairchem's merged-composition check (`on_predict_check`)
    runs on the REAL atoms at (re)capture. (merge_mole requires constant reduced composition anyway.)
* Forces returned = static forces[:N] (view); ghost forces are exactly 0 (src == tgt, masked energy).
* Per call (no host sync): copy real rows, refill ghost rows + mask only when N changed, pad edges, eager in-place
  topology update of the fused op (as for E padding), replay.

## Experiments
Test script `benchmarks/uma_fused/npad_seq.py` (new): systems = full CH4 system minus k removal units; unit = 1 C + its
4 nearest H + 4 nearest O (ch4_*_splited is C:H:O = 1:4:4 — removing other mixes changes the reduced composition and
fairchem then silently FALLS BACK from the merged-MOLE fast path: re-init, model no longer compiled -> eager forward
inside the capture -> "Cannot copy between CPU and CUDA tensors during capture" (cost me 4 runs, logs npad_s1..s6)).
Each system gets a fresh radius_graph_pbc_cuda list (6 A). (1) on the first system: ungraphed unpadded fused predict
vs GraphedPredict(pad=1.01, pad_atoms=1.02); ghost-leak test (ghost rows changed to Z=8 + random positions in the
static buffers, replay, compare); (2) the sequence through ONE GraphedPredict, epoch bumped per system, per-predict
times (`gp(d)`, no caller clone) and forces vs fairchem compiled on the same system.

### P1 (20:15) 2k, TF32, RAD_FOLD=1, default mode (logs/npad_s7_2k.log; E_cap = 1.01 E then)
All systems within N_cap: no re-capture, 1st predict after the change 12.0-12.9 ms, steady 8.8-9.0 ms. One re-capture
at k=7 because E grew past E_cap (E_cap was 1.01 E, independent of N_cap) -> fixed: E_cap = 1.01 * E * N_cap / N + ghosts.
Forces vs fairchem 8.1-8.5e-4 rel (usual 8.3e-4), energy 0.09-0.14 eV (usual ~0.1 eV at 2k, FP16 operands).

### P2 (20:20) 2k deterministic (`--deterministic`, seeded; logs/npad_s10_2k_det.log)
* ungraphed unpadded run-to-run bitwise; padded graphed run-to-run bitwise.
* **ghost leak test: real forces + energy BITWISE identical after changing all 39 ghost rows (Z 1->8, random pos)**;
  ghost forces exactly 0.
* padded (N 1908 -> N_cap 1947, E 73268 -> E_cap 75553) vs unpadded ungraphed: forces rel 4.0e-4, energy 9e-3 eV
  (5e-9 rel) — not bitwise. Same size as NOTES_HOST's edge-padding-only difference (7.8e-4 / 6e-10): rounding-order
  change of N-/E-length reductions (cuBLAS rows are M-independent: checked, Linear on x[:N] == Linear(x)[:N] bitwise
  in TF32 and FP32 at these shapes), amplified like the atomics noise (fairchem run-to-run is 7.7e-4).
* sequence deterministic: 16.0 ms steady (deterministic fallbacks), no re-capture within N_cap.

### P3 (20:21-20:23) 16k, TF32, RAD_FOLD=1, default mode (logs/npad_s11_16k.log)
| k removed | N | E | N_cap / E_cap | recapture | 1st/2nd/3rd ms | steady `gp(d)` ms | forces vs fairchem | energy diff |
|---|---|---|---|---|---|---|---|---|
| 40 | 15642 | 559526 | 15955 / 576743 | (first capture) | 56.6/51.2/50.9 | 50.89 | 9.93e-4 | 1.08 eV |
| 35 | 15687 | 561692 | same | 0 | 56.1/51.2/51.2 | 50.87 | 9.98e-4 | 1.17 |
| 45 | 15597 | 556948 | same | 0 | 55.6/50.9/51.0 | 50.81 | 9.91e-4 | 1.10 |
| 38 | 15660 | 560406 | same | 0 | 55.8/51.1/50.9 | 50.79 | 9.77e-4 | 1.10 |
| 0 | 16002 | 580148 | 16323 / 598025 (growth) | 1 (capture 30 ms, no warm-up) | 90.1/52.4/52.3 | 52.14 | 1.05e-3 | 1.15 |
| 20 | 15822 | 569358 | same | 0 | 57.1/52.4/52.2 | 52.11 | 1.01e-3 | 1.11 |
(usual fused vs fairchem at 16k: forces 1.05e-3, energy ~1.2 eV.) Ghost forces exactly 0 (313 ghosts).

### P4 (20:28) 16k deterministic (logs/npad_s12_16k_det.log)
Run-to-run bitwise (ungraphed and padded graphed); **ghost leak test bitwise** (313 ghosts changed to Z=8 + random pos:
real forces / energy unchanged bit for bit); ghost forces exactly 0; padded vs unpadded forces rel 5.1e-4, energy
1.9e-2 eV (1.2e-9 rel) = rounding order. Growth N 15642 -> 16002 > N_cap: one re-capture (52 ms capture, no warm-up).

### P5 (20:24-) canonical e2e (`--whole-graph`, + new flag `--pad-atoms`), logs/npad_e2e_<sys>_pa<p>.log
| system | pad_atoms | fairchem | fused ms/predict | after nbr change (fused) | forces vs fairchem |
|---|---|---|---|---|---|
| 2k | off (canonical) | 22.06 | **9.75** | 12.9 / 10.0 / 10.0 | 8.35e-4 |
| 2k | 1.02 | 22.22 | 10.16 | 13.3 / 10.3 / 10.3 | 8.00e-4 |
| 16k | off (canonical) | 121.15 | **52.15** | 56.8 / 52.4 / 52.3 | 1.07e-3 |
| 16k | 1.02 | 121.38 | 53.32 | 57.8 / 53.6 / 53.3 | 1.04e-3 |
Atom padding at its default headroom costs ~+0.4 ms (2k) / +1.2 ms (16k) at steady state: +2 % ghost atoms and
E_cap = 1.01 * 1.02 E (+3 % edges, the padding edges are real work for the fused op / radial / wigner).
Canonical command (no `--pad-atoms`) unchanged: 9.75 / 52.15 ms.
| 2k | 1.01 (`--pad 1.005`) | 21.36 | 9.95 | 13.2 / 10.3 / 10.2 | 8.23e-4 |
| 16k | 1.01 (`--pad 1.005`) | 120.88 | 52.64 | 57.4 / 53.0 / 52.9 | 1.05e-3 |
Smaller headroom (atoms 1 %, edges 0.5 % * N_cap/N) costs +0.2 / +0.5 ms.

## Open / next
* Padded vs unpadded is not bitwise (forces 4-5e-4 rel, energy ~1e-9 rel, deterministic mode) although ghosts are
  provably inert (bitwise leak test). Not pinned down: candidates are reductions whose length changes N -> N_cap /
  E -> E_cap (deterministic index_add in balance_channels / energy sum, edge-length kernels, fused-op tile packing
  near the end of the list). cuBLAS node GEMMs ruled out (row results M-independent).
* Distributed MD: halo atoms are just more "real" rows here; the mask must then also exclude halo atoms from the
  energy (owned atoms only) — the same `_npad_mask` mechanism can carry an owned-atom mask.
* fairchem's merged-MOLE check: a composition change makes fairchem's predict silently re-init the model unmerged and
  uncompiled (no error!). GraphedPredict checks at (re)capture only (on the real atoms); per-call atom-count changes
  are not checked (merge_mole requires a fixed reduced composition anyway).
* Fused op capacity (1.15 x first N_cap / E_cap): growth beyond it re-allocates -> warm-up + capture path (as before).
