"""In-process A/B of k1_cute compile-time env configs (module reloaded per config), interleaved timing.
    SWEEP='K1C_AST=4,K1C_WST=6;K1C_AST=6,K1C_WST=6' python benchmarks/uma_fused/sweep_k1c.py --capture $UMA_CAP16K
"""
import argparse, os, importlib
import torch
import dynamis_model.nnp.uma_fused.k1_cute as mod
from dynamis_model.nnp.uma_fused.k1_conv1 import K1 as K1T
ap = argparse.ArgumentParser(); ap.add_argument("--capture", required=True); ap.add_argument("--layer", type=int, default=2)
ap.add_argument("--nt", type=int, default=4842); ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--synthetic", action="store_true")
args = ap.parse_args()
L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt")); w = {k: v.cuda() for k, v in L["weights"].items()}
if args.synthetic:
    nt = args.nt; Ep = nt * 128
    torch.manual_seed(0); A = (torch.randn(Ep, 2304, device="cuda") * 0.5).half()
else:   # real A = K0 output (as test_block_fwd_b4.py; TILE_LOCAL=1 packing)
    import sys
    os.environ.setdefault("TILE_LOCAL", "1"); os.environ.pop("R_ILV", None)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_block_fwd_v3 import prepare
    from _k0_gen import k0
    inp, _, _, E, Ep = prepare(args.capture, args.layer, no_ref=True, save=True)
    nt = Ep // 128
    A = torch.empty(Ep, 2304, dtype=torch.float16, device="cuda")
    k0[(Ep // 2,)](inp["x"], inp["src"], inp["tgt"], inp["d"], inp["r"], A, BE=2, SCALE=1, num_warps=2)
    del inp; torch.cuda.synchronize()
z = torch.empty(nt, 144, 128, 8, dtype=torch.float16, device="cuda"); g = torch.empty(nt, 32, 128, 8, dtype=torch.float16, device="cuda")
z0, g0 = z.clone(), g.clone()
kt = K1T(w["W0"], w["W1"], w["W2"], w["b0"]); kt(A, z0, g0)
fns = {"triton": lambda: kt(A, z, g)}
for cfg in os.environ["SWEEP"].split(";"):
    for kv in cfg.split(","):
        if kv: k, v = kv.split("="); os.environ[k] = v
    mname = os.environ.pop("MOD", "k1_cute")
    m = importlib.reload(importlib.import_module("dynamis_model.nnp.uma_fused." + mname))
    k = m.K1(w["W0"], w["W1"], w["W2"], w["b0"]); k(A, z, g); torch.cuda.synchronize()
    ok = torch.equal(z[:, :48], z0[:, :48])
    fns[cfg] = (lambda k=k: k(A, z, g))
    print(f"{cfg}: compiled, ctas {k.num_ctas}, z0 bitwise vs triton {ok}, z all {torch.equal(z[:, :48], z0[:, :48]) and (z.float()-z0.float()).abs().max().item()}", flush=True)
    for kv in cfg.split(","):
        if kv: os.environ.pop(kv.split("=")[0], None)
def tm(fn, n=100):
    for _ in range(10): fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n
if os.environ.get("BURST"):   # unthrottled timing: bursts of BURST calls after 60 ms idle (GPU at the power cap otherwise)
    import time
    nb = int(os.environ["BURST"])
    def tm(fn, n=None):
        ts = []
        for _ in range(8):
            torch.cuda.synchronize(); time.sleep(0.06)
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            fn(); s.record()
            for _ in range(nb): fn()
            e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) / nb)
        return sorted(ts)[len(ts) // 2]
res = {}
for r in range(args.reps):
    for n, f in fns.items(): res.setdefault(n, []).append(tm(f))
for n, v in res.items(): print(f"{n:40s} min {min(v):.3f} med {sorted(v)[len(v)//2]:.3f}  {[round(x, 3) for x in v]}")
if os.environ.get("ENERGY") == "1":   # energy per call (NVML total energy counter) + sustained time per call
    import ctypes, time
    nv = ctypes.CDLL("libnvidia-ml.so.1"); nv.nvmlInit_v2()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    _h = ctypes.c_void_p(); nv.nvmlDeviceGetHandleByIndex_v2(int(vis), ctypes.byref(_h))
    class _P:
        @staticmethod
        def nvmlDeviceGetTotalEnergyConsumption(h):
            v = ctypes.c_ulonglong(); nv.nvmlDeviceGetTotalEnergyConsumption(h, ctypes.byref(v)); return v.value
    pynvml = _P; hdl = _h
    for rep in range(2):
        for n, f in fns.items():
            for _ in range(20): f()
            torch.cuda.synchronize(); time.sleep(0.5)
            e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(hdl); t0 = time.time(); k = 0
            while time.time() - t0 < 2.0:
                for _ in range(20): f()
                torch.cuda.synchronize(); k += 20
            dt = time.time() - t0
            e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(hdl)
            print(f"{n:40s} sustained {dt * 1e3 / k:.3f} ms/call, {(e1 - e0) / k:.3f} mJ/call, {(e1 - e0) / 1e3 / dt:.0f} W")
