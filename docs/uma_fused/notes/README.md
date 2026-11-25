# Development notes (verbatim)

Session notes from the UMA fused-path / distributed integration work (Nov 2026), copied unchanged from the
development worktrees. Code comments refer to them by file name (`NOTES_*.md`). They contain measurements,
commands and dead ends; paths under `/mnt/home/...`, `logs/` and `Dynamis-wt/` refer to the developer's
machine and are not part of the repository. Prune or condense before pushing.
* `NOTES_BIG.md`: single-GPU crash at >= 32k atoms (fairchem Triton + CuTe int32 row offsets, graph memory) -> `pr/uma-large-system-int64`.
* `NOTES_OVH.md`: single-GPU per-call overhead (chunked packer, W=1 shortcut, AtomicData w/o validation, skin list) -> `pr/uma-call-overhead-skin`.
* `NOTES_DET.md`: bitwise run-to-run reproducibility of the fused path (fixed rotation angle, column sums, pos_diff op, deterministic gate) -> `pr/uma-deterministic`.
* `NOTES_FP32REF.md`: FP32 reference on the mixed CH4/O2 set (make_ref_mixed / cmp_ref_mixed / dist_bench_fp32).
* `NOTES_PORT3.md`: verification after merging the large-system, overhead and determinism fixes (numbers the rebased stack is compared against).
