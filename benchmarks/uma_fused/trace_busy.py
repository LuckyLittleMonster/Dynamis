"""GPU busy (union of kernel / memcpy / memset intervals) vs wall span of a torch-profiler chrome trace.

    python benchmarks/uma_fused/trace_busy.py logs/host_prof_graph_ch4_2k_splited.json
"""
import json
import sys

for path in sys.argv[1:]:
    ev = json.load(open(path))["traceEvents"]
    gpu = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev
                 if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"))
    if not gpu:
        print(path, "no GPU events")
        continue
    busy, cur_s, cur_e, gaps = 0.0, *gpu[0], []
    for s, e in gpu[1:]:
        if s > cur_e:
            busy += cur_e - cur_s
            gaps.append(s - cur_e)
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    span = gpu[-1][1] - gpu[0][0]
    gaps.sort(reverse=True)
    print(f"{path}: {len(gpu)} GPU ops, span {span / 1e3:.2f} ms, busy {busy / 1e3:.2f} ms, idle {(span - busy) / 1e3:.2f} ms "
          f"({len(gaps)} gaps; largest {[round(g, 1) for g in gaps[:8]]} us; gaps < 5 us total "
          f"{sum(g for g in gaps if g < 5) / 1e3:.2f} ms)")
