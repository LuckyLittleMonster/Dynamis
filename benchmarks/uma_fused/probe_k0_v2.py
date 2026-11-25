"""K0 variants (cache hints) on top of the generated _k0_gen.py; timing only (same math).
    python benchmarks/uma_fused/probe_k0_v2.py --capture $UMA_CAP16K"""
import argparse, os, sys, importlib.util, torch
sys.path.insert(0, os.path.dirname(__file__))
base = open(os.path.join(os.path.dirname(__file__), "_k0_gen.py")).read()
def variant(name, rad_ev, d_ev, st_cm, x_ev):
    s = base
    s = s.replace(".to(tl.float32)\n    tl.store", ".to(tl.float32)\n    tl.store")
    s = s.replace("ch[None, :]).to(tl.float32)\n    tl.store", "ch[None, :]" + rad_ev + ").to(tl.float32)\n    tl.store")
    s = s.replace("+ ch[None, :]).to(tl.float32)\n    x", "+ ch[None, :]" + x_ev + ").to(tl.float32)\n    x")
    import re
    s = re.sub(r"tl\.load\(d_ptr \+ e\[:, None\] \* 81 \+ (\d+)\)", lambda m: f"tl.load(d_ptr + e[:, None] * 81 + {m.group(1)}{d_ev})", s)
    s = s.replace("y.to(tl.float16))", "y.to(tl.float16)" + st_cm + ")")
    p = os.path.join(os.path.dirname(__file__), f"_k0_gen_{name}.py")
    open(p, "w").write(s)
    spec = importlib.util.spec_from_file_location(f"_k0_gen_{name}", p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.k0
ap = argparse.ArgumentParser(); ap.add_argument("--capture", required=True); ap.add_argument("--layer", type=int, default=1)
args = ap.parse_args()
g = torch.load(os.path.join(args.capture, "graph.pt")); L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
ei = g["edge_index"].cuda(); E = ei.shape[1]; Ep = (E + 127) // 128 * 128
def padrows(t):
    o = torch.zeros((Ep,) + t.shape[1:], dtype=t.dtype, device="cuda"); o[:E] = t; return o.contiguous()
x = L["x"].cuda().half().contiguous(); src = padrows(ei[0].int()); tgt = padrows(ei[1].int())
D = padrows(g["wigner"].cuda().reshape(-1, 81).float()); rad = padrows(L["radial"].cuda().half())
A = torch.empty(Ep, 2304, dtype=torch.float16, device="cuda"); Aref = torch.empty_like(A)
def tm(fn, it=20):
    for _ in range(3): fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(it): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / it
EF = ', eviction_policy="evict_first"'; EL = ', eviction_policy="evict_last"'
vs = {"base": ("", "", "", ""), "radEF": (EF, "", "", ""), "radEF_dEF": (EF, EF, "", ""), "radEF_xEL": (EF, "", "", EL),
      "radEF_stCS": (EF, "", ', cache_modifier=".cs"', ""), "radEF_dEF_xEL": (EF, EF, "", EL)}
first = None
for nm, v in vs.items():
    k = variant(nm, *v)
    for BE, nw in ((8, 4), (16, 4), (16, 8), (32, 8)):
        fn = lambda: k[(Ep // BE,)](x, src, tgt, D, rad, A, BE=BE, SCALE=1, num_warps=nw)
        fn(); torch.cuda.synchronize()
        if first is None: Aref.copy_(A); first = 1
        ok = torch.equal(A, Aref)
        print(f"{nm:14s} BE={BE:2d} nw={nw}: {tm(fn):.3f} ms  same={ok}", flush=True)
