"""Direction B+C3 end-to-end prototype (three kernels), forward WITH contract-v2 saving:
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
k2_host = importlib.import_module("dynamis_model.nnp.uma_fused." + os.environ.get("K2_MOD", "cute_block_fwd_k2s")).block_fwd_host
from _k0_gen import k0  # noqa: E402  (written by probe_k0_rotate.py)

ap = argparse.ArgumentParser()
ap.add_argument("--capture", required=True)
ap.add_argument("--layer", type=int, default=1)
ap.add_argument("--no-ref", action="store_true")
args = ap.parse_args()
inp, ref64, out_fc, E, Ep = prepare(args.capture, args.layer, no_ref=args.no_ref, save=True)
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

def k0_run():
    k0[(Ep // 8,)](x16, src, tgt, D, rad, A, BE=8, SCALE=1, num_warps=4)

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
a = tuple(cu(inp[k]) for k in ORDER) + (nsm,)
t0 = time.time()
f2 = cute.compile(k2_host, *a, 0, False)
print(f"E={E} tiles={nt}; K2 compile {time.time() - t0:.1f}s")

def all_run():
    k0_run(); (k1t_run if os.environ.get("K1T", "1") == "1" else k1_run)(); f2(*a)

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

def tm(fn, n=20):
    for _ in range(3): fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n
print(f"K1 cuBLAS GEMMs only {tm(lambda: (torch.addmm(b0g, A[:, :768], W0gt, out=grm), torch.mm(A[:, :768], W0st), torch.mm(A[:, 768:1792], W1t), torch.mm(A[:, 1792:], W2t))):.3f} ms | K1 cuBLAS + Triton ilv/sigmoid {tm(k1t_run):.3f} ms")
print(f"K0 {tm(k0_run):.3f} ms | K1 (cuBLAS + torch glue) {tm(k1_run):.3f} ms | K2 {tm(lambda: f2(*a)):.3f} ms | total {tm(all_run):.3f} ms")
