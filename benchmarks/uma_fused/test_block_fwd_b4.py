"""Round 2: = test_block_fwd_b3.py + K1T=3 (default): K1 = fused persistent Triton GEMMs with bias/sigmoid/ilv
epilogue (k1_triton3.K1). K1T=1: cuBLAS + Triton glue (round 1), K1T=0: cuBLAS + torch glue.
Direction B+C3 end-to-end prototype (three kernels), forward WITH contract-v2 saving:
  K0 (Triton, probe_k0_rotate.k0): A = radial * D x[src|tgt] (M-row order, FP16) [Ep, 2304]
  K1 (cuBLAS stand-in + torch glue): zp = conv1 pre-activations (+bias), g = sigmoid(gate) -> ilv FP16
  K2 (cute_block_fwd_k2s): z = act(zp) * g, conv2, inverse rotation + node reduction
    TILE_LOCAL=1 python benchmarks/uma_fused/test_block_fwd_b3.py --capture $UMA_CAP2K [--layer 1] [--no-ref]
(R_ILV must NOT be set: K0 reads radial row-major.)
"""
import argparse, os, sys, time
os.environ.pop("R_ILV", None)
import torch
import cutlass.cute as cute
sys.path.insert(0, os.path.dirname(__file__))
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
from test_block_fwd_v3 import prepare, ORDER, cu  # noqa: E402
import importlib
k2_host = importlib.import_module("dynamis_model.nnp.uma_fused." + os.environ.get("K2_MOD", "cute_block_fwd_k2t")).block_fwd_host
from _k0_gen import k0  # noqa: E402  (written by probe_k0_rotate.py)

ap = argparse.ArgumentParser()
ap.add_argument("--capture", required=True)
ap.add_argument("--layer", type=int, default=1)
ap.add_argument("--no-ref", action="store_true")
ap.add_argument("--max-edges", type=int, default=0)
args = ap.parse_args()
inp, ref64, out_fc, E, Ep = prepare(args.capture, args.layer, max_edges=args.max_edges, no_ref=args.no_ref, save=True)
L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
w = {k: v.cuda() for k, v in L["weights"].items()}
H = L["H"]
W0t, W1t, W2t = w["W0"].half().t().contiguous(), w["W1"].half().t().contiguous(), w["W2"].half().t().contiguous()
b0h = w["b0"].half()
x16, src, tgt, D, rad = inp["x"], inp["src"], inp["tgt"], inp["d"], inp["r"]
assert rad.dim() == 2
A = torch.empty(Ep, 2304, dtype=torch.float16, device="cuda")
h0 = torch.empty(Ep, 640, dtype=torch.float16, device="cuda")
zrm = torch.empty(Ep, 9 * H, dtype=torch.float16, device="cuda")
nt = Ep // 128

K0_BE, K0_NW = int(os.environ.get("K0_BE", "2")), int(os.environ.get("K0_NW", "2"))  # round 2: BE=2 nw=2 1.05 ms vs BE=8 nw=4 1.14
def k0_run():
    k0[(Ep // K0_BE,)](x16, src, tgt, D, rad, A, BE=K0_BE, SCALE=1, num_warps=K0_NW)

import triton, triton.language as tl

@triton.jit
def to_ilv(src_ptr, dst_ptr, NC: tl.constexpr, SIG: tl.constexpr, NCD: tl.constexpr = 0, C0: tl.constexpr = 0):
    # one program = one 128-edge tile x 128 columns: row-major [Ep, NC] -> ilv (Ep/128, NC/8, 128, 8)
    t = tl.program_id(0)
    cb = tl.program_id(1)
    e = tl.arange(0, 128)
    c = cb * 128 + tl.arange(0, 128)
    v = tl.load(src_ptr + (t * 128 + e[:, None]) * NC + c[None, :])
    if SIG:
        v = tl.sigmoid(v.to(tl.float32)).to(tl.float16)
    ND: tl.constexpr = NC if NCD == 0 else NCD   # destination width (ilv), source cols land at C0 + c
    cd = C0 + c
    tl.store(dst_ptr + t * 128 * ND + (cd[None, :] // 8) * 1024 + e[:, None] * 8 + (cd[None, :] % 8), v)

grm = torch.empty(Ep, 256, dtype=torch.float16, device="cuda")
W0gt, W0st = W0t[:, :256].contiguous(), W0t[:, 256:].contiguous()
b0g, b0s = b0h[:256].contiguous(), b0h[256:].contiguous()

zs = torch.empty(Ep, 384, dtype=torch.float16, device="cuda")
z1 = torch.empty(Ep, 512, dtype=torch.float16, device="cuda")
z2 = torch.empty(Ep, 256, dtype=torch.float16, device="cuda")

def k1t_run():
    n640 = os.environ.get("K1_N640") == "1"
    if n640:
        torch.addmm(b0h, A[:, :768], W0t, out=h0)        # gate | s0 in one N = 640 GEMM (A0 read once)
    else:
        torch.addmm(b0g, A[:, :768], W0gt, out=grm)
        torch.addmm(b0s, A[:, :768], W0st, out=zs)
    torch.mm(A[:, 768:1792], W1t, out=z1)
    torch.mm(A[:, 1792:], W2t, out=z2)
    if n640:
        to_ilv[(nt, 3)](h0[:, 256:], inp["save_z"], NC=640, SIG=False, NCD=1152, C0=0)
        to_ilv[(nt, 2)](h0, inp["save_g"], NC=640, SIG=True, NCD=256, C0=0)
    else:
        to_ilv[(nt, 3)](zs, inp["save_z"], NC=384, SIG=False, NCD=1152, C0=0)
        to_ilv[(nt, 2)](grm, inp["save_g"], NC=256, SIG=True)
    to_ilv[(nt, 4)](z1, inp["save_z"], NC=512, SIG=False, NCD=1152, C0=384)
    to_ilv[(nt, 2)](z2, inp["save_z"], NC=256, SIG=False, NCD=1152, C0=896)

def k1_run():
    torch.addmm(b0h, A[:, :768], W0t, out=h0)  # fp32 accumulate, bias in the epilogue, one FP16 rounding
    zrm[:, :384].copy_(h0[:, 256:])
    torch.mm(A[:, 768:1792], W1t, out=zrm[:, 384:896])
    torch.mm(A[:, 1792:], W2t, out=zrm[:, 896:])
    inp["save_z"].copy_(zrm.view(nt, 128, 9 * H // 8, 8).permute(0, 2, 1, 3))
    inp["save_g"].copy_(torch.sigmoid(h0[:, :256].float()).half().view(nt, 128, 32, 8).permute(0, 2, 1, 3))

nsm = torch.cuda.get_device_properties(0).multi_processor_count
inp_k2 = dict(inp)
if os.environ.get("K2_MOD", "cute_block_fwd_k2t").endswith("d"):   # tile-transposed dinv for K2d
    inp_k2["dinv"] = inp["dinv"].view(nt, 128, 81).permute(0, 2, 1).contiguous().view(Ep, 81)
import cuda.bindings.driver as _cuda
_cnt = torch.full((1,), nt, dtype=torch.int32, device="cuda")
def _k2args(d):   # signature after agent B: ... dbg, cnt, save_z, save_g, save_v, num_ctas, stream
    l = []
    for k in ORDER:
        l.append(cu(d[k]))
        if k == "dbg":
            l.append(cu(_cnt))
    return tuple(l) + (nsm, _cuda.CUstream(torch.cuda.current_stream().cuda_stream))
a = _k2args(inp_k2)
t0 = time.time()
f2 = cute.compile(k2_host, *a, int(os.environ.get("K2_PROBE", "0")), False)   # K2_PROBE: timing probes (64 = no MMAs)
print(f"E={E} tiles={nt}; K2 compile {time.time() - t0:.1f}s")
if os.environ.get("COMPILE_ONLY") == "1":   # k2c: compile (and dump with CUTE_DSL_KEEP) only, no GPU timing
    sys.exit(0)

import triton as _tr
_tr.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device="cuda"))
_K1 = importlib.import_module(os.environ.get("K1_MOD", "k1_triton3")).K1
k1f = _K1(w["W0"], w["W1"], w["W2"], w["b0"])
def k1f_run():
    k1f(A, inp["save_z"], inp["save_g"])
K1T = os.environ.get("K1T", "3")
k1_sel = {"3": k1f_run, "1": k1t_run, "0": k1_run}[K1T]
def all_run():
    k0_run(); k1_sel(); f2(*a)

all_run(); torch.cuda.synchronize()
out = inp["node_out"]
rel = lambda p, q: ((p.double() - q.double()).norm() / q.double().norm()).item()
if ref64 is not None:
    print(f"B+C3 node messages vs fp64: {rel(out, ref64):.2e}")
    perm = inp["_perm"].cuda(); valid = perm >= 0
    from test_block_fwd_v3 import ilv_rows
    for name, key, ref in zip(("zp", "gate"), ("save_z", "save_g"), inp["_saveref"][:2]):
        got = ilv_rows(inp[key])[valid].double(); exp = ref[perm[valid]]
        print(f"saved {name}: rel err vs fp64 {((got - exp).norm() / exp.norm()).item():.2e}")
o1 = out.clone(); all_run(); torch.cuda.synchronize()
print(f"bitwise reproducible: {torch.equal(o1, out)}")
if os.environ.get("NO_TIME") == "1":   # k2c: correctness only
    sys.exit(0)

def tm(fn, n=20):
    for _ in range(3): fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n
print(f"K1 cuBLAS GEMMs only {tm(lambda: (torch.addmm(b0g, A[:, :768], W0gt, out=grm), torch.mm(A[:, :768], W0st), torch.mm(A[:, 768:1792], W1t), torch.mm(A[:, 1792:], W2t))):.3f} ms | K1 cuBLAS + Triton ilv/sigmoid {tm(k1t_run):.3f} ms")
print(f"K0 {tm(k0_run):.3f} ms | K1 (K1T={K1T}) {tm(k1_sel):.3f} ms | K2 {tm(lambda: f2(*a)):.3f} ms | total {tm(all_run):.3f} ms")
print(f"total again {tm(all_run):.3f} ms")
if os.environ.get("AB_K0") == "1":   # in-process A/B of K0 configs (process-to-process spread of K2 is ~10 %)
    res = {}
    for rep in range(5):
        for cfg in ((8, 4), (2, 2)):
            K0_BE, K0_NW = cfg
            res.setdefault(cfg, []).append(tm(all_run, 50))
    for cfg, v in res.items():
        print(f"K0 BE={cfg[0]} nw={cfg[1]}: total {sorted(v)}")
if os.environ.get("AB_K2ENV"):   # in-process A/B of a K2 compile-time env flag, e.g. AB_K2ENV=K2_BLOCKED
    flag = os.environ["AB_K2ENV"]
    mod = importlib.import_module("dynamis_model.nnp.uma_fused." + os.environ.get("K2_MOD", "cute_block_fwd_k2t"))
    fs = {}
    for val in os.environ.get("AB_VALS", "0,1").split(","):
        os.environ[flag] = val
        mod = importlib.reload(mod)
        fs[val] = cute.compile(mod.block_fwd_host, *a, 0, False)
    res = {}
    for rep in range(5):
        for val, fk in fs.items():
            res.setdefault(val, []).append(tm(lambda: (k0_run(), k1_sel(), fk(*a)), 50))
    for val, v in res.items():
        print(f"{flag}={val}: total {[round(x, 3) for x in sorted(v)]}")
if os.environ.get("AB_K2CFG"):   # in-process A/B of env configs of K2_MOD: "name:K=V,K=V;name2:K=V"
    mod = importlib.import_module("dynamis_model.nnp.uma_fused." + os.environ.get("K2_MOD", "cute_block_fwd_k2t"))
    fs = {}
    for cfg in os.environ["AB_K2CFG"].split(";"):
        name, kv = cfg.split(":")
        for item in kv.split(","):
            if item:
                k_, v_ = item.split("=")
                os.environ[k_] = v_
        mod = importlib.reload(mod)
        fs[name] = cute.compile(mod.block_fwd_host, *a, 0, False)
    res = {}
    for rep in range(5):
        for name, fk in fs.items():
            res.setdefault(name, []).append(tm(lambda: (k0_run(), k1_sel(), fk(*a)), 50))
    for name, v in res.items():
        print(f"{name}: total {[round(x, 3) for x in sorted(v)]}")
if os.environ.get("AB_K2MOD"):   # in-process A/B of K2 modules, e.g. AB_K2MOD=cute_block_fwd_k2s,cute_block_fwd_k2t
    fs = {}
    a_d = _k2args(dict(inp, dinv=inp["dinv"].view(nt, 128, 81).permute(0, 2, 1).contiguous().view(Ep, 81)))
    a_n = _k2args(inp)
    args_of = {}
    for mn in os.environ["AB_K2MOD"].split(","):
        args_of[mn] = a_d if mn.endswith("d") else a_n
        fs[mn] = cute.compile(importlib.import_module("dynamis_model.nnp.uma_fused." + mn).block_fwd_host, *args_of[mn], 0, False)
    res = {}
    for rep in range(5):
        for mn, fk in fs.items():
            res.setdefault(mn, []).append(tm(lambda: (k0_run(), k1_sel(), fk(*args_of[mn])), 50))
    for mn, v in res.items():
        print(f"{mn}: total {[round(x, 3) for x in sorted(v)]}")
if os.environ.get("WAITS") == "1":   # K2_PROBE=128: accumulated wait cycles of CTA 0 per role slot (last launch)
    inp["dbg"].zero_(); f2(*a); torch.cuda.synchronize()
    d = inp["dbg"].cpu().tolist()
    names = {40: "MMA a-ring", 41: "MMA w-ring", 42: "MMA conv1 acc acq", 43: "MMA conv2 acc acq (Q free / z ready)", 44: "MMA V-stage wait", 45: "MMA ab3 full wait", 50: "epi acc wait (gate/z)", 51: "epi Q full wait", 52: "epi ab3 empty wait", 60: "prod a-ring"}
    for k, n in names.items():
        print(f"wait {n}: {d[k] / 1.9e3:.1f} us total")
if os.environ.get("RPROBE") == "1":   # k2b K2B_RPROBE per-row stamps (5 per row: start, Q full, Q released, ab3 acquired, committed)
    all_run(); torch.cuda.synchronize()
    d = inp["dbg"].cpu().tolist()
    st = [d[40 + k] if k < 24 else d[104 + k - 24] for k in range(45)]
    t0 = st[0]
    for r in range(9):
        a = st[r * 5: r * 5 + 5]
        if os.environ.get("K2B_RPROBE") == "3":
            print(f"row {r}: select {(a[1] - a[0]) / 1.9e3:5.2f} | stores {(a[2] - a[1]) / 1.9e3:5.2f} | fence {(a[3] - a[2]) / 1.9e3:5.2f} | commit {(a[4] - a[3]) / 1.9e3:5.2f}"); continue
        print(f"row {r}: start {(a[0] - t0) / 1.9e3:6.2f} us | Qwait {(a[1] - a[0]) / 1.9e3:5.2f} | Qread {(a[2] - a[1]) / 1.9e3:5.2f} | ab3wait {(a[3] - a[2]) / 1.9e3:5.2f} | write+commit {(a[4] - a[3]) / 1.9e3:5.2f}")
if os.environ.get("TIMELINE") == "1":   # K2 epilogue phase stamps of CTA 0, rounds 2 and 3 (last launch)
    all_run(); torch.cuda.synchronize()
    d = inp["dbg"].cpu().tolist()
    for t in range(2):
        ep = d[t * 64: t * 64 + 23]; t0 = ep[0]
        seq = [("gate acc", ep[22]), ("gate zp/g", ep[20]), ("m1 z", ep[1]), ("m1 red x4", ep[4]), ("m2 z", ep[2]),
               ("m2 red x2", ep[5]), ("s0 z", ep[3]), ("m0 red x3", ep[6]), ("Y out", ep[21])]
        print(f"round {t + 2} K2 epilogue (us @1.9GHz, cumulative): " + "  ".join(f"{n}:{(v - t0) / 1.9e3:.1f}" for n, v in seq))
