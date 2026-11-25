# NOTES_MTS — r-RESPA multiple-time-step feasibility study (uma-s-1p2 + cheap fast model)

Worktree `/mnt/home/hqin1/git/Dynamis-wt/mts`, GPU 3. Code in `mts_study/` (standalone, no Dynamis changes):
* `mtslib.py`   System (topology: 222 CH4 + 444 O2, bonds/angles), UMA wrapper (fairchem predict, TF32 eager,
  external graph from `radius_graph_pbc_cuda`, cutoff 6, rebuilt every full eval), `Bonded` fast model
  (polynomial bonds/angles fitted by force matching), `respa()` integrator (fp64 x, v), `langevin()` (BAOAB).
* `setup_equil.py N GAMMA`  MB 298 K + BAOAB Langevin (dt 0.5 fs) -> `runs/equil.pt` (x, v, (x,F) snapshots for fitting B).
* `run_nve.py NAME METHOD DT K PS [--diag]`  NVE from equil.pt; METHOD vv | A | B2 | B4 -> `runs/NAME.pt`.
* `cost.py [--compile]`  per-eval cost of full / molecular-graph UMA / bonded model.
* `analyze.py`  table.
Units eV, A, amu, fs (ACC = 9.6485e-3 A/fs^2 per eV/(A amu)). Energy used = referenced energy
(`undo_element_references=False`) so fp32 sum resolution is fine (~3e-4 eV total).

## !!! BUG FOUND (affects Dynamis UMAModel and benchmarks/profile_uma_breakdown.load_data) !!!
fairchem (escn_md._generate_graph, external graph) computes `vec = pos[ei[0]] - pos[ei[1]] + cell_offsets @ cell`.
`radius_graph_pbc_cuda` returns offsets `co` such that the correct input is **+co**; Dynamis passes **-co**
(`dynamis_model/src/dynamis_model/nnp/uma.py:947`, `benchmarks/profile_uma_breakdown.py:139`).
Evidence (`mts_study/signcheck.py`, ch4_2k, eager TF32): energy under rigid translations of the periodic system
* -co : 2741.80, 2510.89, 2564.89, 2705.89 eV   (NOT translation invariant: periodic-image edges have |vec| up to 106 A,
        envelope kills them -> atoms near the box faces see vacuum)
* +co : 2222.701, 2222.711, 2222.713, 2222.704 eV (invariant to TF32 noise)
Consequences seen: with -co, NVE at dt 0.05/0.1/0.5 fs all heat 298 -> ~900 K in 5 fs and lose energy conservation by
meV/atom independent of dt (energy jumps when atoms wrap), and the CH4/O2 system "reacts" (H2, C-C, OH form, C-H up to
19 A) within 0.6 ps of Langevin. With +co: dEtot ~0.1 meV/atom over 25 fs at dt 0.5 fs, T stays ~300 K.
Performance benchmarks are unaffected (same edge count), but every physical result through UMAModel with PBC is wrong.
Only verified in this standalone harness on the single-GPU path; the distributed backbone path was NOT checked.
Also: spin=1 (singlet) for 444 O2 is unphysical (true state: 444 triplets, multiplicity 889 > UMA max 100). Kept spin=1.

## Status / log
* 23:40 start. 23:53 bug found + fixed in mtslib (offset sign). Equilibration rerun (1000 steps, gamma 0.03/fs).
* Cost eager TF32 (2k, first measurement, with the wrong offsets — same edge count): full 57-62 ms, molecular-graph
  UMA 53-57 ms (!), bonded (torch autograd, unoptimised) 3.7 ms.  => model A is NOT cheaper at 2k atoms: UMA cost here
  is node/launch dominated, 15x fewer edges saves ~8%.
* 23:55 equil done (BAOAB 0.5 ps, gamma 0.03/fs): T 304 K, Epot 1.1025 eV/atom (referenced), stable, molecules intact.
* Fast model B fitted by force matching to F_full on 34 equil snapshots (every 5 fs, last 0.33 ps):
  - B2 harmonic (E = sum c1 d + c2 d^2, d = r - r_ref / theta - theta_ref): CH c2 15.70 eV/A^2 (k = 31.4), OO c2 43.2 (k = 86),
    HCH c2 1.60 eV/rad^2.  Captures 97.45% of F_full variance.
  - B4 quartic in d: captures 98.32%.  (CH c3 -32.8, c4 46.9; OO c3 -82.3, c4 210; HCH c3 -0.43, c4 -0.13)
* 23:56 NVE runs launched (all from equil.pt, 1 ps, inner dt 0.5 fs). Several first-wave jobs OOMed
  (13 GB / process, 19 processes); relaunched with xargs -P 5 (`mts_study/launch2.sh`, joblist2.txt).
* Early: B2 K=8 (Dt 4 fs) blows up at < 100 fs; B4 K=12 (6 fs) heats (+4, +11 meV/atom at 96/192 fs) then blows up at
  288 fs; B4 K=16 (8 fs) blows up < 100 fs.  B2/B4 at K = 2, 4, 6 stable over the first 100-200 fs (|dE| < 0.11 meV/atom).
* Model C (UMA with backbone.num_layers = L < 4, same heads, full graph; `mts_study/probe_C.py`): untrained truncation is
  useless as a fast model: rel. MSE |F_full - F_C|^2 / |F_full|^2 = 2.75 (L=1), 4.09 (L=2), 2.62 (L=3) — larger than F itself;
  cost (contended GPU, interleaved) L=1 ~0.75-1.1x of L=4 -> graph/embedding/Wigner/launch overhead dominate. Dead end
  without retraining (a distilled 1-layer head would be needed).
* 00:04 interim: plain VV dt 2 fs heats from 100 fs (+1.2, +3.1, +24 meV/atom at 100/200/300 fs) and blows up at ~400-500 fs.
  RESPA B4 K=8 (outer 4 fs) completes 1 ps, |dEtot| <= 0.36 meV/atom, no clear drift; B2 K=8 blows up < 100 fs
  (anharmonic bond terms matter at the stability edge). Added runs: B4_K10, B4_K8L (2 ps), A_K12 (`launch3.sh`).
* 00:08 provisional analysis vs ref025 (0.5 ps only; final table below uses ref05 1 ps): plain VV stable at 1 and 1.5 fs
  (drift ~0, fluct 0.022 / 0.046 meV/atom) but C-H stretch peak blue-shifts 3134 -> 3166 -> 3229 cm^-1 and H VACF error
  0.046 / 0.10; VV 2 fs blows up. RESPA (inner 0.5 fs): B4 stable to K=8 (4 fs, drift +0.003, fluct 0.074), K=10 (5 fs)
  drifts +1.5 meV/atom/ps (near C-H half-period 5.3 fs), K=12 blows up; B2 drifts at K=6 (+0.75) and blows up at K=8;
  A (molecular-graph UMA) stable at K=8 (drift ~0, fluct 0.020) but A costs ~ as much as the full model (eager).

## RESULTS (00:15 UTC) — all NVE from the same equilibrated state (`runs/equil.pt`), 1 ps unless noted
Full table: `mts_study/runs/table_eager.txt` (`C_FULL=56.5 C_A=51.3 C_B=0.48 python analyze.py ref05 <runs...>`).
Cost per eval, idle GPU 3, 2k atoms, eager TF32 (`cost.py`): full UMA 56.5 ms, molecular-graph UMA (A) 51.3 ms,
bonded B (torch autograd eager, host sync) 3.36 ms, bonded B torch.compile'd 0.48 ms. Compiled UMA: see below.
cost/ref = (C_full/(K dt) + C_fast/dt) / (C_full/0.5 fs); ref = VV 0.5 fs.  drift meV/atom/ps, fluct meV/atom.
VACF err = RMS diff of normalised VACF (H/C/O, lags <= 150 fs) vs ref05 (noise floor ~0.002); rmsd = position RMSD (A)
vs ref05 trajectory from identical start, at 96/192 fs. nu_CH = peak of C-H bond-length spectrum (ref 3134 cm^-1).

| method | dt/K (outer) | cost/ref | drift | fluct | <CH>/sd A | nu_CH | VACF err H/C/O | rmsd 96/192 fs |
|---|---|---|---|---|---|---|---|---|
| VV ref | 0.5 | 1.00 | +0.009 | 0.009 | 1.0924/.0281 | 3134 | - | - |
| VV | 0.25 (0.5 ps) | 2.00 | +0.008 | 0.008 | 1.0923/.0281 | 3134 | (0.5 ps window) | 0.003/0.005 |
| VV | 1.0 | 0.50 | -0.005 | 0.022 | 1.0925/.0288 | 3166 | .035/.014/.007 | 0.011/0.022 |
| VV | 1.5 | 0.33 | +0.002 | 0.046 | 1.0926/.0299 | 3229 | .091/.035/.017 | 0.028/0.039 |
| VV | 2.0 | 0.25 | blows up ~300-500 fs | | | | | |
| RESPA A | K=2 (1 fs) | 1.41 | -0.008 | 0.009 | 1.0923/.0282 | 3134 | .002/.001/.001 | 0.000/0.001 |
| RESPA A | K=4 (2 fs) | 1.16 | -0.004 | 0.012 | = | 3134 | .001/.001/.001 | 0.001/0.002 |
| RESPA A | K=6 (3 fs) | 1.08 | +0.005 | 0.013 | = | 3137 | .002/.003/.003 | 0.002/0.005 |
| RESPA A | K=8 (4 fs) | 1.03 | +0.001 | 0.020 | = | 3134 | .002/.002/.004 | 0.003/0.008 |
| RESPA A | K=12 (6 fs) | 0.99 | +0.174 | 0.039 | = | 3161 | .005/.002/.005 | 0.009/0.025 |
| RESPA B2 | K=2 | 0.51 | -0.012 | 0.010 | = | 3134 | .002/.001/.001 | 0.001/0.001 |
| RESPA B2 | K=4 (2 fs) | 0.26 | +0.015 | 0.025 | 1.0924/.0282 | 3167 | .007/.005/.001 | 0.003/0.006 |
| RESPA B2 | K=6 (3 fs) | 0.175 | +0.75 | 0.142 | 1.0927/.0294 | 3170 | .028/.012/.002 | 0.010/0.019 |
| RESPA B2 | K=8 (4 fs) | 0.13 | blows up < 100 fs | | | | | |
| RESPA B4 | K=2 | 0.51 | -0.004 | 0.010 | = | 3134 | .002/.002/.001 | 0.000/0.001 |
| RESPA B4 | K=4 (2 fs) | 0.26 | -0.014 | 0.015 | 1.0924/.0282 | 3134 | .003/.003/.001 | 0.001/0.003 |
| RESPA B4 | K=6 (3 fs) | 0.175 | -0.016 | 0.031 | 1.0924/.0282 | 3137 | .006/.005/.001 | 0.003/0.007 |
| RESPA B4 | K=8 (4 fs) | 0.133 | +0.003 | 0.074 | 1.0924/.0283 | 3134 | .011/.009/.002 | 0.006/0.014 |
| RESPA B4 | K=8, 2 ps | 0.133 | +0.022 | 0.069 | stable 2 ps | | | |
| RESPA B4 | K=10 (5 fs) | 0.108 | +1.48 | 0.319 | 1.0927/.0304 | 3167 | .027/.017/.003 | |
| RESPA B4 | K=12 / 16 | | blow up at 288 / 96 fs | | | | | |
(With the eager bonded model actually used in the runs, 3.36 ms/eval: B4 K=8 cost/ref = 0.18 instead of 0.133.)
T drifts 304 -> ~332 K average in every run (incl. reference): equilibration from the lattice start was incomplete
(potential still relaxing); identical in all runs, so comparisons are fair, but absolute T is not 298 K.

Smoothness (ref05 trajectory, 1 ps, per-element force power spectra; `diagF` in runs/ref05.pt):
| force | H rms eV/A | H power >1000 / >2500 cm^-1 | H autocorr t1/2 | C rms | O rms | O t1/2 |
|---|---|---|---|---|---|---|
| F_full | 0.605 | 1.00 / 0.78 (peak 3136) | 2.0 fs | 1.16 | 0.85 | 3.5 fs |
| F_full - F_A | 0.030 | 0.08 / 0.03 | 25.5 fs | 0.042 | 0.303 (static offset) | > 40 fs |
| F_full - F_B2 | 0.101 | 0.77 / 0.34 (peak 1334) | 2.5 fs | 0.151 | 0.213 | 22.5 fs |
| F_full - F_B4 | 0.079 | 0.86 / 0.21 (peak 1334) | 3.5 fs | 0.083 | 0.198 | 22.5 fs |
=> A's slow force is genuinely slow (95% of power < 1000 cm^-1) and 20x smaller than F_full; the bonded models
leave a 0.08-0.10 eV/A residual on H that is still FAST (H-C-H bend 1334 cm^-1 + C-H stretch 3100 cm^-1:
bend-stretch coupling, anharmonicity, environment modulation of the intramolecular force constants).
Stability limits match resonance theory for the C-H stretch (P = 10.6 fs): B2 fails between P/pi = 3.4 fs and 4 fs,
B4 is fine at 4 fs but drifts at 5 fs ~ P/2 (linear resonance), A (tiny fast residual) drifts weakly only at 6 fs.

Bug scope note: `-cell_offsets` also appears in `dynamis_model/nnp/mace.py` and `dynamis_model/tests/test_uma_model.py`.
MACE computes vec = pos[ei[1]] - pos[ei[0]] + shifts, for which -co IS correct (checked: max |vec| = 6.0 A with -co in
that convention). fairchem/UMA uses pos[ei[0]] - pos[ei[1]] + shifts -> needs +co. A test comparing UMAModel against
fairchem on the same -co input cannot catch it; a rigid-translation invariance test (`mts_study/signcheck.py`) does.
Whether DistributedESCNMDBackbone (uma.py ~l.290) rebuilds vec itself was NOT checked.

Compiled costs (stock fairchem torch.compile TF32, idle GPU 3, `cost.py --compile`): full 22.7 ms, molecular-graph UMA (A)
15.3 ms (only 1.5x cheaper despite 15x fewer edges), bonded B compiled 0.50 ms.
cost/ref with compiled costs (ref = VV 0.5 fs = 45.4 ms/fs): VV1 0.50, VV1.5 0.33; A K=4/8: 0.92/0.80 (never beats VV 1 fs);
B4 K=4/6/8: 0.27/0.19/0.147  => B4 K=8 is 3.4x cheaper than VV 1 fs and 2.3x cheaper than VV 1.5 fs (K=6: 2.6x / 1.8x).
With the fused path (full ~9 ms at 2k) the 0.5 ms torch bonded model would be ~30% of the K=8 cost -> needs a fused
analytic bonded kernel (~0.02 ms) to keep the 3x.
* 00:14 launched 5 ps stability runs: B4_K8_5ps, B4_K6_5ps, vv15_5ps, vv1_5ps (`launch4.sh`).

## VERDICT (feasibility)
Feasible, modest gain: r-RESPA with a force-matched anharmonic bonded fast model (B4) + full UMA every 4 fs conserves the
full-model energy (drift ~0, fluct 0.07 meV/atom) and reproduces structure/dynamics better than plain VV at 1 fs, for
~1/4 of the full-model evaluations of VV 1 fs => ~2.3-3.4x net speedup over the best plain-VV step that is stable
(1-1.5 fs; 2 fs blows up). Hard ceiling: outer step ~4 fs (C-H stretch resonance P/pi..P/2 = 3.4-5.3 fs) -> beyond that
needs resonance-free schemes (isokinetic/Nose-Hoover-chain RESPA, mollified impulse) and/or H-mass repartitioning.
UMA itself as the fast model (A, molecular graph) gives the best slow force but costs 0.67x (compiled) / 0.9x (eager) of
the full model at 2k atoms -> useless as is; truncated UMA (C) is useless without training.
What a distilled fast model must provide: conservative per-molecule (intramolecular) energy that reproduces F_full on
H to <= ~0.03 eV/A RMS with < ~10% residual power above 1000 cm^-1 (what A achieves; B4 leaves 0.08 eV/A, 86% fast:
missing bend-stretch coupling/anharmonic & environment-dependent terms), at cost <= ~1/20 of the full model
(it is called K=8x more often: cost/fs = C_full/(K dt) + C_fast/dt). Then K=8-12 (4-6 fs) becomes the limit, set
only by resonance, not by the residual.

## Open / next session
* 5 ps runs (above) -> check long-time drift of B4 K=6/8 vs VV 1/1.5 fs (table: `python analyze.py ref05 <names>`).
* Equilibrate longer (T still drifting 304 -> 332 K) and repeat at a true 298 K; larger system (16k) where A/C costs differ.
* Resonance-free variants (Morrison/Leimkuhler isokinetic RESPA; mollified impulse MOLLY) to push outer step to 6-10 fs.
* Fix the UMA cell_offsets sign in Dynamis (needs coordinator/user decision; not touched here).
* Caveat found 00:20: T rises steadily (304 -> 343 K at 1 ps, 354 K at 2 ps, 363 K at 2.5 ps) because Epot drops
  ~5 meV/atom/ps: molecules stay intact (max C-H 1.21, O=O 1.25 A) but O2...O2 pairs approach 1.52 A
  (18 intermolecular O-O < 2 A after 2 ps in B4_K8L) -> slow O2 association, almost certainly the spin=1 (all-singlet)
  artifact. The integrator comparisons are unaffected (all runs see it; energy conservation measured on E_full + KE),
  but this is not a clean 298 K non-reactive fluid. Next session: use a non-reactive system (e.g. CH4-only or a
  closed-shell liquid) or a proper spin treatment.
* 00:21 5 ps runs: B4 K=8 (4 fs) drift +0.007 meV/atom/ps, fluct 0.063; B4 K=6 (3 fs) drift -0.004, fluct 0.030 -> both
  stable over 5 ps (1251 / 1668 full evals). vv1_5ps / vv15_5ps still running (see below).
* 00:25 5 ps VV: VV 1 fs drift +0.001, fluct 0.021; VV 1.5 fs drift +0.012, fluct 0.045 (C-H sd 0.0300 vs 0.0286 RESPA).
  => over 5 ps, RESPA B4 K=6 (3 fs outer) conserves energy as well as VV 1.5 fs (fluct 0.030 vs 0.045, drift -0.004 vs +0.012)
  at 0.57x its cost (compiled), and K=8 is comparable at 0.44x. All runs finished; GPU 3 idle. Session ends here.
