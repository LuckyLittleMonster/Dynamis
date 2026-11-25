"""K1 CuTe (k1_cute.K1, paired-CTA) vs Triton K1 (k1_conv1.K1) on synthetic A with real layer weights.
    python benchmarks/uma_fused/test_k1c.py --capture $UMA_CAP16K --layer 2 --nt 4842 [--no-time]
"""
import argparse, os, time
import torch
from dynamis_model.nnp.uma_fused.k1_conv1 import K1 as K1T
import importlib
K1C = importlib.import_module("dynamis_model.nnp.uma_fused." + os.environ.get("K1C_MOD", "k1_cute")).K1

ap = argparse.ArgumentParser()
ap.add_argument("--capture", required=True)
ap.add_argument("--layer", type=int, default=2)
ap.add_argument("--nt", type=int, default=4842)
ap.add_argument("--cnt", type=int, default=0)
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--iters", type=int, default=20)
args = ap.parse_args()
L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
w = {k: v.cuda() for k, v in L["weights"].items()}
nt = args.nt
Ep = nt * 128
torch.manual_seed(0)
A = (torch.randn(Ep, 2304, device="cuda") * 0.5).half()
mk = lambda: (torch.full((nt, 144, 128, 8), float("nan"), dtype=torch.float16, device="cuda"),
              torch.full((nt, 32, 128, 8), float("nan"), dtype=torch.float16, device="cuda"))
zt, gt = mk(); zc, gc = mk()
kt = K1T(w["W0"], w["W1"], w["W2"], w["b0"])
t0 = time.time()
kc = K1C(w["W0"], w["W1"], w["W2"], w["b0"])
cnt = torch.full((1,), args.cnt or nt, dtype=torch.int32, device="cuda")
kt(A, zt, gt, cnt)
kc(A, zc, gc, cnt)
torch.cuda.synchronize()
print(f"nt={nt} ctas={kc.num_ctas} compile+run {time.time() - t0:.1f}s")
nv = args.cnt or nt
for nm, a, b in (("z", zc, zt), ("g", gc, gt)):
    a, b = a[:nv].float(), b[:nv].float()
    nan = torch.isnan(a).sum().item()
    d = (a - b).abs()
    rel = ((a - b).norm() / b.norm()).item()
    print(f"{nm}: nan {nan} rel {rel:.2e} maxabs {d.nan_to_num(1e9).max().item():.2e} neq {(a != b).float().mean().item():.2e}")
    # per column-group error map
    if nm == "z":
        for c0, c1, lab in ((0, 32, "z0a"), (32, 48, "z0b"), (48, 80, "m1re"), (80, 112, "m1im"), (112, 144, "m2")):
            aa, bb = a[:, c0:c1], b[:, c0:c1]
            print(f"   {lab}: rel {((aa - bb).norm() / bb.norm()).item():.2e} neq {(aa != bb).float().mean().item():.2e}")
if args.cnt:
    print("untouched beyond cnt:", torch.isnan(zc[nv:]).all().item(), torch.isnan(gc[nv:]).all().item())
z1, g1 = zc.clone(), gc.clone()
kc(A, zc, gc, cnt); torch.cuda.synchronize()
print("bitwise reproducible:", torch.equal(z1[:nv], zc[:nv]) and torch.equal(g1[:nv], gc[:nv]))
if not args.no_time:
    def tm(fn, n=args.iters):
        for _ in range(3): fn()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n): fn()
        e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n
    for r in range(3):
        print(f"K1 Triton {tm(lambda: kt(A, zt, gt, cnt)):.3f} ms | K1 CuTe {tm(lambda: kc(A, zc, gc, cnt)):.3f} ms")
