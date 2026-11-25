# NOTES_INTEG — merged Dynamis integration (coordinator, 2026-11-25 01:30 UTC)

Worktree `Dynamis-wt/integ` = integ-b (distributed: SymmMemExchanger, ghost-target edge pre-filter, dist_bench.py)
+ integ-a (single GPU: UMAModel(fused=..., fused_graph=...), _needs_exchange, eval() once, dynamis_fused.py with
use_op + compile assert, dynamis_md.py, test_uma_fused_single_gpu.py). uma.py = integ-a's file + integ-b's 3 hunks
(filtered_to_local / "edges_local_only", prefilter block in __call__). Pre-merge copies: integ-a/, integ-b/ worktrees.

## Cell-offset sign fix (coordinator)
radius_graph_pbc_cuda returns offsets in fairchem's convention: vec = pos[e0] - pos[e1] + off @ cell (verified:
with +off all 310 periodic edges of ch4_2k are <= 6 A; with -off all of them are 6-70 A, i.e. dropped).
Fixed `-cell_offsets` -> `cell_offsets` in: dynamis_model/nnp/uma.py (UMAModel.__call__), tests/test_uma_model.py,
benchmarks/profile_uma_breakdown.py, benchmarks/uma_fused/{e2e_forces.py, e2e_graph.py, npad_seq.py}.
NOT changed (correct for their own conventions): mace.py (-off: vec = pos[recv]-pos[send]+shift), orb.py
(pos[e1]-pos[e0]-off@cell). All results measured before this fix (timings fine; physics/NVE wrong for periodic edges)
must be re-validated.

Env: `source wt_env_v.sh` (GPUs 0,3: validation agent) / `source wt_env_m.sh` (GPUs 1,2: multi-GPU agent).

## Velocity units fix (01:45 UTC, reader agent)
* `dynamis_state/src/csrc/trajectory_reader.cpp`: an extended-xyz `momenta` column (ASE, amu*A/t_ase) is now
  converted with v = p / m * ase.units.fs (`kAseTimeUnitsPerFs = 0.09822694788464063`) -> A/fs, the unit of
  MolecularInfo. `vel`/`velo`/`velocities` columns and the binary `.dynamis` `velocity` field are unchanged
  (both already A/fs; checked). Tests: `dynamis_state/tests/test_velocity_units.py` (new) + updated
  `test_io.py::test_xyz_momenta_column_divided_by_mass`.
* .so in this worktree: built with `pip wheel --no-build-isolation --no-deps -C build-dir=<scratch> ./dynamis_state`
  (NOT installed) and copied to `dynamis_state/src/dynamis_state/` (`dynamis_state_impl.*.so` +
  `libdynamis_state_timing.so`). `.wt_site/sitecustomize.py` now also redirects `dynamis_state` to the worktree
  (only if that .so exists). NOTE: this build also contains the worktree's uncommitted `timing.cpp`
  capture-aware Timer change (mtime 01:25), and the worktree timing lib is the one loaded process-wide
  (integrator's .so reuses it by soname, verified via /proc/self/maps). Integrator tests 20/20, dynamis_state
  tests (CPU + GPU subset) and dynamis_model push_buffer tests pass with it. To rebuild after editing
  dynamis_state C++: same pip wheel command (env per memory env-gb200-node: CUDA_HOME, CUDA_INC_PATH,
  -DCMAKE_CUDA_ARCHITECTURES=100, CMAKE_BUILD_PARALLEL_LEVEL=4), unzip, copy both .so files.
* CH4 files: with the fix, ch4_2k_splited.xyz reads as **1379 K** (== ASE get_temperature), NOT 298 K: the generator
  (03_generate_ch4.py) draws momenta N(0, 0.5) independent of mass and only labels the header T_K=298.
  So the reader no longer inflates velocities 10.18x (Ekin was ~36 keV), and drivers no longer need to replace
  velocities for unit reasons -- but a 298 K start still needs the Maxwell-Boltzmann re-draw (MD_TEMP_K) that
  the drivers already do; keep it.

## CH4 momenta fix (02:00 UTC 11-25, data agent; CPU only, no commits)
* Root cause (see "Velocity units fix"): `03_generate_ch4.py` wrote ASE `momenta` = N(0, 0.5) per component for
  every atom regardless of mass -> the files are ~1377-1395 K while the header says `T_K=298`.
* `experiments/exp_datasets/scripts/03_generate_ch4.py` (this worktree) = the main checkout's version WITH the
  user's uncommitted `--format npz|both` / `write_npz` edits, plus: `build_momenta(species, seed, temperature_K)`
  now draws Maxwell-Boltzmann momenta with per-atom masses (ASE `thermalize_momenta` == deprecated alias
  `MaxwellBoltzmannDistribution` in ASE 3.29, fallback to the latter on older ASE; then `Stationary`), same frozen
  RNG stream `RandomState(seed + MOMENTA_STREAM_OFFSET)`; `MOMENTA_STD` / `--momenta-std` replaced by
  `--temperature` (default 298, also written as header `T_K`); ASE is imported lazily (npz-only runs don't need it);
  docstring updated. Positions / npz path untouched. NOTE: `scripts/checksums.txt` ch4 xyz hashes are now stale
  for regenerated files (positions columns unchanged, momenta columns differ) -- not updated here.
* New tool `experiments/exp_datasets/scripts/fix_ch4_momenta.py`: copies header + species/position text of each
  atom line verbatim and rewrites only the momenta columns with `03_generate_ch4.build_momenta` at the header's
  T_K (seed by variant: splited 42, cluster 43). Writes to a separate dir, never overwrites without `--overwrite`.
  `python experiments/exp_datasets/scripts/fix_ch4_momenta.py <baselines>/ch4_*k_splited.xyz --out-dir /mnt/home/hqin1/data/uma_fused/ch4_mb`
  (all 11 sizes in 6 s).
* Output: `/mnt/home/hqin1/data/uma_fused/ch4_mb/ch4_{1,2,4,...,1024}k_splited.xyz` (all xyz sizes, 1k-1024k).
  Not converted: the npz-only sizes (>= 2048k) -- they carry no momenta at all.
* Verification: (a) fixed generator run for 1k/2k/16k/128k == fix-tool output byte-for-byte (cmp);
  (b) species+position text columns (chars 1-44) byte-identical to the originals for all 11 files; (c) ASE:
  positions/cell/pbc/numbers/info `array_equal`; (d) Dynamis reader (`wt_env_v.sh`, CUDA_VISIBLE_DEVICES=""):
  `atom_positions`/`atom_types` `torch.equal` original vs new; |P_com| <= 2e-6. Temperatures (COM removed,
  3N-3 dof; ASE and Dynamis reader agree to 0.01 K):
  1k 299.58 | 2k 296.62 | 4k 298.61 | 8k 297.20 | 16k 297.65 | 32k 298.32 | 64k 297.08 | 128k 297.08 |
  256k 297.62 | 512k 297.79 | 1024k 297.56 K   (originals: 1377-1395 K).
* Use: `DYNAMIS_DATA_DIR=/mnt/home/hqin1/data/uma_fused/ch4_mb` for the drivers that read `<dir>/<system>.xyz`
  (benchmarks/uma_fused/dynamis_md.py, dist_md.py, dist_bench.py, dist_capture_test.py; benchmarks/_ch4_io.py
  prefers .npz but this dir only has .xyz, same positions). Drivers can then keep the file's velocities
  instead of the MD_TEMP_K Maxwell-Boltzmann re-draw (the re-draw is still fine; it just is no longer required).
  Sizes >= 2048k exist only as npz in the main baselines dir -> keep DYNAMIS_DATA_DIR at the default for those.
