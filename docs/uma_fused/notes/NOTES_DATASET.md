# NOTES_DATASET — mixed, UMA-equilibrated CH4/O2 benchmark set (dataset agent, 2026-11-25 03:26-05:15 UTC)

Worktree `integ`, GPU 3 (+ GPUs 0,2 under gpu0/gpu2 locks for 2-GPU checks while they were idle), no commits, no library
edits; edited/added only in `experiments/exp_datasets/scripts/`. Work products + logs:
`/mnt/home/hqin1/data/uma_fused/ch4_mixed_eq_work/` (`<run>.log`, `<run>_metrics.jsonl` = metrics every 500 steps,
`<run>.npz` = final state; `ch4_<k>k*` = Bussi stage, `lgv_<k>k*` = Langevin stage, `verify_all*.txt`).

## TL;DR
* **Set: `/mnt/home/hqin1/data/uma_fused/ch4_mixed_eq/ch4_<k>k_mixed.xyz`, k = 1 2 4 8 16 32 64 128 256 512 1024**
  (system names `ch4_<k>k_mixed`, `DYNAMIS_DATA_DIR=/mnt/home/hqin1/data/uma_fused/ch4_mixed_eq`). Random mixed placement
  (uniform density, random orientations, min 2.2 A between molecules) -> UMA-s-1p2 quench 200 fs + Bussi NVT 3 ps
  (16k: 7 ps) -> **Langevin NVT 2 ps (gamma = 1/100 fs) at 298 K** for 1k/2k/4k/8k/16k; larger sizes = periodic
  replicas (2^3 / 4^3) of the equilibrated 4k / 8k / 16k with fresh 298 K Maxwell-Boltzmann momenta. Headers carry
  T_K, source chain + seeds, protocol, replication. `v1_bussi/` = the earlier Bussi-only version: do NOT use (below).
* **Bussi-only equilibration was wrong** (as is any global velocity rescaling after a quench, e.g. the
  validate/nve_equil.py protocol): molecular translation was at 450-490 K and rotation+vibration at 200-220 K after
  3-7 ps (total 298 K), because intramolecular modes exchange energy with translation on >> ps time scales; an MB
  re-draw of such a state drops T 291 -> 265-272 K within 100 fs (seen W=1 and W=2). Fixed by the per-atom Langevin
  stage: T_trans / T_int = 298 / 297 after 250 fs; C-H now 0.98-1.23 A (thermal) instead of 1.07-1.11 (frozen).
  With the final 16k an MB re-draw (dist_md) stays at 298 -> 305 K over 500 fs.
* Verified on every file (Dynamis TrajectoryReader, section 4): positions in [0, L); T = 298.00 K (3N-3, COM removed)
  with T_trans ~= T_int; slab C/(C+O2) per ~9.5 A slab 0.27-0.41 on x/y/z (splited: x 0.00-1.00); intact molecules.
* NVE from the final files: 2k 2000 steps T 296 -> mean 304 +- 5, ~310 K at 1 ps; 16k 1000 steps 298 -> mean
  302 +- 2 (305 at 500 fs); Etot drift -0.01 / -0.05 eV (the old xyz heated 298 -> ~420 K). The residual slow
  heating is Epot released by O2 association (next point).
* **Not a stationary state — model/spin issue.** With uma-s-1p2 (omol, system spin = 1) O2 molecules associate:
  intermolecular O-O < 2.0 A for 4.5-5.7 % of O2 within ~1 ps (then flat), while O-O < 2.5 A pairs keep growing
  (16k: 785 random -> 1360 after Bussi -> 2307 after Langevin -> 2388 after +0.5 ps NVE); local O fraction around
  C 0.80 (random) -> 0.72-0.77, composition variance 1.1-1.7x binomial: slow O2 clustering / micro-demixing; Epot
  still falling (16k -53 eV/ps in the last Langevin ps = -3.3 meV/atom/ps; 8k -31; NVE 16k -11 eV/ps). It got
  stronger once translation was no longer at 490 K. Spin cannot be set physically: UMA's spin embedding is a
  101-row lookup (multiplicity <= 100); the true 2*n_O2+1 (889 at 2k) device-asserts. For halo/scaling benchmarks
  the files are fine (uniform, mixed, thermal); long MD will keep clustering O2.
* **Library finding: single-GPU UMA crashes at >= 32k atoms**: fused-graph (32k, 64k: cudaErrorIllegalAddress),
  stock compiled (32k: illegal address surfacing in inductor autotuning), stock eager (32k:
  CUBLAS_STATUS_EXECUTION_FAILED in a strided-batched GEMM in backward). 32k = 1.16M edges; likely a 32-bit
  size/stride overflow. Per-rank sizes in distributed runs are <= 16k so unaffected; worth a ticket. Hence 32k/64k
  are replicas (2^3 x 4k / 2^3 x 8k), not directly equilibrated.
* Ghost growth (16k, W=2, 1000 steps, no repartition): real Dynamis run 2324/2368 -> 2726/2661 (x1.17/1.12;
  old splited x1.46/1.49 from 1160); offline proxy x1.15; the rest is diffusion roughening of a fixed partition.

## 1. Generator: `03_generate_ch4.py --variants random` (task 1)
* New opt-in variant `random`; default behaviour unchanged (regenerated splited 2k/16k byte-identical to `ch4_mb/`,
  old `mixed` 2k byte-identical to the pre-edit script); user's `--format npz|both` edits and the MB-momenta fix kept.
* `random_placement()`: random sequential addition of rigid CH4 (C-H 1.09) / O2 (1.21) in species-shuffled order;
  centre uniform in [0, L)^3, orientation = uniform random unit quaternion; trial rejected if any atom is within
  `--min-dist` (2.2 A) of an atom of another molecule (periodic, cell list). 3.6-3.8 trials/molecule, 1k-64k in 16 s.
  Same size/box/composition table as splited, positions in [0, L). Seed 44 (`default_seed()`), MB momenta at
  `--temperature` (existing `build_momenta`). Deterministic (re-run cmp identical); NOT platform bit-exact like
  splited (quaternions from Gaussians), stated in the docstring.
* Raw files: `/mnt/home/hqin1/data/uma_fused/ch4_mixed_raw/ch4_{1,2,4,8,16,32,64}k_random.xyz`
  (`python 03_generate_ch4.py --variants random --sizes 1 2 4 8 16 32 64 --out-dir <dir>`): min intermolecular
  2.20 A, O frac around C 0.79-0.80 (= random), composition var/binomial 0.88, cell cv 0.16-0.20.

## 2. Equilibration: `equilibrate_ch4_uma.py` (task 2)
Dynamis Simulator W=1, Verlet dt 0.5 fs, `UMAModel("uma-s-1p2", omol, fused=True, fused_graph=True)`, TF32 compiled,
`DYNAMIS_UMA_GRAPH_PAD=1.03`. Stage A: quench 400 steps from v=0 (per-atom speed clip at 3 sigma(50 K) + global
rescale to <= 50 K every step; first-step max |F| 2.5-3.4 eV/A; Epot -37 eV at 2k / -321 eV at 16k), then Bussi
(tau 100 fs) 6000 steps (16k: + 8000 steps, seed 2027). Stage B (`--thermostat langevin`, now the default): per-atom
OU velocity update v <- c v + sqrt(1-c^2) sigma xi after every Verlet step (c = exp(-dt/100 fs)), COM removed,
4000 steps (2 ps), from the stage-A state (`--quench-steps 0`). Metrics every 500 steps: T, Epot, T_trans/T_int,
slab/cell composition, O frac around C (6 A), min intermolecular distances by pair type, O-O association counts,
bond lengths. Commands (env: `source wt_env_v.sh; PYTHONPATH=<snapshot site> FP16_PARTS=off CUDA_VISIBLE_DEVICES=3`):
`python experiments/exp_datasets/scripts/equilibrate_ch4_uma.py --xyz <raw>/ch4_16k_random.xyz --out <work>/ch4_16k --nvt-steps 6000 --thermostat bussi`
`python .../equilibrate_ch4_uma.py --xyz <set>/v1_bussi/ch4_16k_mixed.xyz --out <work>/lgv_16k --quench-steps 0 --nvt-steps 4000 --thermostat langevin --seed 3016`
NVE checks: `--quench-steps 0 --nvt-steps 0 --nve-steps N [--dump-every k]`. Other options: `--no-fused`, `--no-compile`, `--spin`.

Stage B (Langevin 2 ps) results (T_trans / T_int at its start: 451-492 / 199-219 K):
| size | T mean last ps | Epot slope last ps (eV/ps) | O frac @C end | O-O <1.6/<2.0/<2.5 A end (n O2) | cell cv | comp. var/binom | T_trans/T_int end (inst.) |
|---|---|---|---|---|---|---|---|
| 1k | 301.6 | -4 | 0.762 | 1 / 9 / 133 (222) | 0.198 | 0.96 | 308/310 |
| 2k | 295.8 | -6 | 0.770 | 0 / 23 / 270 (444) | 0.244 | 1.13 | 288/288 |
| 4k | 301.6 | -18 | 0.746 | 3 / 37 / 617 (888) | 0.237 | 1.40 | 304/303 |
| 8k | 298.5 | -31 | 0.752 | 0 / 75 / 1118 (1778) | 0.240 | 1.35 | 301/295 |
| 16k | 299.1 | -53 | 0.723 | 4 / 185 / 2307 (3556) | 0.259 | 1.72 | 300/301 |
(1k uses 10 A cells, others ~9.5 A; the jsonl of the 2k Bussi run has the old self-inclusive O-frac metric.)
Stage A (Bussi) for reference: 2k Epot flat after 1.5 ps; >= 4k still -5..-14 eV/ps at 3 ps, 16k -8 eV/ps at 7 ps;
O frac @C 16k 0.797 -> 0.747 (3 ps) -> 0.731 (7 ps); O-O<2.0 A 0 -> 166 -> 203. In stage B Epot first rises (the
cold vibrations warm up: 16k ~+80 eV in 0.5 ps), then falls again (O2 clustering, faster now that translation is
at 298 instead of ~490 K).

## 3. Output set (task 3) — `/mnt/home/hqin1/data/uma_fused/ch4_mixed_eq/`
`replicate_ch4_eq.py <work>/lgv_<k>k.npz --rep 1 2 4 --out-dir <set> --source-note ...`: molecules made whole in the
small box, tiled n^3, wrapped into [0, nL); n = 1 keeps the equilibrated velocities (rescaled to exactly 298 K, COM
removed), n > 1 re-draws MB momenta at 298 K (RandomState(7 + n)) so images do not move in lockstep (valid now that
the source is equipartitioned). ASE `momenta` column (p = m v / ase.units.fs); never overwrites.
| file | N | L (A) | from | original splited N / L |
|---|---|---|---|---|
| ch4_1k_mixed | 999 | 30 | lgv 1k | 999 / 30 |
| ch4_2k_mixed | 1998 | 38 | lgv 2k | 1998 / 38 |
| ch4_4k_mixed | 3996 | 48 | lgv 4k | 3996 / 48 |
| ch4_8k_mixed | 8001 | 60 | lgv 8k | 8001 / 60 |
| ch4_16k_mixed | 16002 | 76 | lgv 16k | 16002 / 76 |
| ch4_32k_mixed | 31968 | 96 | 2^3 x 4k | 32004 / 95 |
| ch4_64k_mixed | 64008 | 120 | 2^3 x 8k | 63999 / 120 |
| ch4_128k_mixed | 128016 | 152 | 2^3 x 16k | 128007 / 151 |
| ch4_256k_mixed | 255744 | 192 | 4^3 x 4k | 256005 / 190 |
| ch4_512k_mixed | 512064 | 240 | 4^3 x 8k | 512001 / 240 |
| ch4_1024k_mixed | 1024128 | 304 | 4^3 x 16k | 1024002 / 302 |
Same density as the source boxes (the original table rounds L, so N/L^3 differs by up to ~1 %).
History: the first (Bussi-only) files are kept in `ch4_mixed_eq/v1_bussi/` (moved, not deleted). Within v1 the 128k/
1024k files were once written with a bookkeeping bug (molecules split by the small-box boundary took atoms from two
images: still a correct periodic tiling, but bonded atoms not adjacent in molecule-major order) and re-written with
the fixed script. Nothing pre-existing was overwritten.

## 4. Verification (task 4)
`python experiments/exp_datasets/scripts/verify_ch4_eq.py <set>/ch4_*k_mixed.xyz` (CPU; full output
`<work>/verify_all_final.txt`):
* All 11 files: inside [0, L) = True; T = 298.00 K; T_trans / T_int 296.5-301.8 / 296.1-298.7 K.
* Min intermolecular distance 1.55-1.64 A, always O...O (associated O2); H...O >= 2.06 A, H...H >= 1.81 A;
  no H abstraction (H-O inter < 1.2 A: 0). O2 bond mean 1.199 (1.12-1.34), C-H mean 1.092 (0.997-1.216): intact.
* Slab C/(C+O2) per ~9.5 A slab: x 0.268-0.412, y 0.263-0.400, z 0.274-0.368 (all files; random expectation
  0.333 +- ~0.03 per slab at 2k; splited x 0.000-1.000). Cell atom counts min 7-27 / max 52-64, cv 0.198-0.259
  (splited 0.26-0.33, raw random 0.16-0.20; an ideal gas of these molecules ~0.34).
* O fraction around C (6 A) 0.723-0.770 (random 0.80, splited 0.00); composition var/binomial 0.96-1.72 (splited 9.9).
* Replicas reproduce their source exactly (all pair counts x8 / x64); the 4^3 files have 4^3 identical position
  copies (momenta independent) -> they decorrelate within a few hundred fs of MD.
NVE checks: 2k (`nvecheck2_2k.log`) and 16k (`ghost2_16k_mixed.log`), see TL;DR.

## 5. Halo / ghost behaviour (16k)
Real 2-GPU Dynamis run on the final file (`DYNAMIS_DATA_DIR=<set> torchrun --nproc_per_node=2
benchmarks/uma_fused/dist_md.py --model fused-graph --system ch4_16k_mixed --steps 1000 --rebalance 0 --halo-log
<work>/dist2b_halo_16k_mixed.npz`, log `dist2b_16k_mixed.log`; sfc_morton edge-weighted, ghost buffer 0.5 A, padded
halo, MB re-draw per rank; GPUs 0,2 under their locks):
| 16k W=2, 1000 steps (500 fs) | n_ghost first -> step 500 -> end (max/first) | per-rebuild max change | halo rebuilds | captures |
|---|---|---|---|---|
| final ch4_16k_mixed r0 / r1 | 2324 -> 2547 -> 2726 (1.18) / 2368 -> 2588 -> 2661 (1.12) | 14-18 (0.7 %) | 154 | 1 |
| v1_bussi mixed (`dist2_*`) r0 / r1 | 2392 -> 2563 -> 2735 (1.14) / 2315 -> 2578 -> 2728 (1.18) | 12-15 (0.6 %) | 128 | 2 |
| splited (NOTES_INTEG_PAD, unpadded) r0 / r1 | 1160 -> max 1698 (1.46) / 1153 -> 1721 (1.49) | 21 (1.8 %) | 126 | 129 |
n_local constant 8001; ghost/local 0.29-0.34 (splited 0.14-0.22: the SFC cut falls into the species gap). Final run:
step median 35.6 ms, Etot drift -0.17 eV, std 0.06 eV; T 298 -> 305 K (v1 run: drift +1.68, std 0.40, T fell to 272).
Offline proxy (`ghost_growth_ch4.py`: W=1 NVE 1000 steps, dumps every 100, partition FIXED at frame 0 = x-slabs,
ghost = other-rank atom within 6.5 A of an owned atom):
| 16k, x-slab partition | W=2 n_ghost first -> 500 fs (growth) | W=4 growth |
|---|---|---|
| ch4_mb splited | 325 / 516 -> 793 / 1073 (2.44x / 2.08x) | 1.36-1.40x |
| v1_bussi mixed (translation ~490 K) | 2251 / 2300 -> 2694 / 2819 (1.20x / 1.23x) | 1.17-1.25x |
| final mixed | 2281 / 2287 -> 2614 / 2634 (1.15x / 1.15x) | 1.11-1.17x |
Mixed starts at the uniform-density value (~2 x 76^2 x 6.5 A x 0.0365 A^-3 ~ 2.7k); the remaining roughly linear
growth is diffusion roughening of a fixed partition (inherent to a liquid -> repartitioning / capacity regrowth).
Also W=1 vs W=2 at identical positions (`dist_bench.py --graph --dump`): v1 mixed 16k energy diff 0.006 eV, forces
rel 1.5e-3 (max 5.5e-3 eV/A); ch4_mb splited 16k 0.035 eV / 8.2e-4: same PES, TF32-level noise.

## Library snapshot (reproducibility)
At 03:32-03:34 UTC another agent edited `integ/dynamis_model` live (uma.py padded-halo default; dynamis_fused.py now
imports `uma_fused.fp16_patches`, absent in integ -> ModuleNotFoundError in new processes; my first 64k/1k/2k-NVE
attempts died on it). The 2k and 16k stage-A runs had started before and used the TF32 path. All later runs used a
frozen copy of `integ/dynamis_model/src` taken 03:36 (`/tmp/claude-11980/.../scratchpad/libsnap/`, via a copied
sitecustomize) with `FP16_PARTS=off` (= TF32 path; the uma.py changes are W>1 exchanger + broadcast-identical for
W=1). The scratchpad may be wiped: to reproduce, use integ with `FP16_PARTS=off`.

## Files
* `experiments/exp_datasets/scripts/03_generate_ch4.py` (random variant); new: `equilibrate_ch4_uma.py`,
  `replicate_ch4_eq.py`, `verify_ch4_eq.py`, `ghost_growth_ch4.py`.
* Data: `ch4_mixed_raw/` (raw random), `ch4_mixed_eq/` (deliverable; `v1_bussi/` superseded), `ch4_mixed_eq_work/`.
