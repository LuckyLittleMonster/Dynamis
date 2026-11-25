"""Radial-fold edge block (FusedEdgeBlockRad, NOTES_RAD.md) vs fp64 autograd and vs the current v3 path.

    python benchmarks/uma_fused/test_rad_fold.py --capture $UMA_CAP2K --hcap <dir with rad{L}.pt> --layer 1
    python benchmarks/uma_fused/test_rad_fold.py --capture $UMA_CAP16K --hcap <2k dir> --synth-h --no-ref   # timing

Reference: radial = h W_last^T + b_last in fp64 -> reference.edge_block_reference -> grads wrt x, wigner,
wigner_inv_env, h. v3 path: radial = F.linear(h, W, b) (fp32 / TF32 as set) -> FusedEdgeBlockV3 -> autograd.
--synth-h: h = silu(randn) [E,128] (timing at 16k, no h capture there); W / b still from --hcap.
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F

import dynamis_model.nnp.uma_fused.reference as R
from dynamis_model.nnp.uma_fused.fused_block_rad import FusedEdgeBlockRad
from dynamis_model.nnp.uma_fused.fused_block_v3 import FusedEdgeBlockV3


def cuda_ms(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(3):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) / iters)
    return min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--hcap", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--synth-h", action="store_true")
    ap.add_argument("--tf32", action="store_true", help="v3 path's F.linear in TF32 (default fp32)")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--no-v3", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    dev = "cuda"
    g = torch.load(os.path.join(args.capture, "graph.pt"))
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    RC = torch.load(os.path.join(args.hcap, f"rad{args.layer}.pt"))
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
    ei = g["edge_index"].to(dev)
    E = ei.shape[1]
    Wl, bl = RC["W"].to(dev).float(), RC["b"].to(dev).float()
    if args.synth_h:
        torch.manual_seed(1)
        h = F.silu(torch.randn(E, 128, device=dev))
    else:
        h = RC["h"].to(dev).float()
        assert h.shape[0] == E
        r = L["radial"].to(dev).double()
        rr = h.double() @ Wl.double().T + bl.double()
        print(f"check: |h W^T + b - captured radial| rel {((rr - r).norm() / r.norm()).item():.2e}")
    leaves = [t.to(dev).float().clone().requires_grad_(True) for t in (L["x"], g["wigner"], g["wigner_inv_env"], h)]
    blk = FusedEdgeBlockRad(w, Wl, bl, dev)
    graph = blk.prepare_graph(ei, leaves[1].detach(), leaves[2].detach())
    Ep = graph["slot"].numel()
    print(f"E={E} Ep={Ep} tiles={Ep // 128}")
    torch.manual_seed(0)
    out = blk.apply(leaves[0], ei, leaves[1], leaves[2], leaves[3], graph=graph)
    gout = torch.randn_like(out)
    grads = torch.autograd.grad(out, leaves, gout)

    blk3 = None if args.no_v3 else FusedEdgeBlockV3(w, dev)

    def v3_step(need_grad=True):
        rad = F.linear(leaves[3], Wl, bl)
        o = blk3.apply(leaves[0], ei, leaves[1], leaves[2], rad)
        if not need_grad:
            return (o,)
        return (o,) + torch.autograd.grad(o, leaves, gout)

    names = ("dx", "dwigner", "dwigner_inv", "dh")
    if not args.no_ref:
        ref_leaves = [t.detach().double().clone().requires_grad_(True) for t in leaves]
        rad64 = ref_leaves[3] @ Wl.double().T + bl.double()
        ref = R.edge_block_reference(ref_leaves[0], ei, ref_leaves[1], ref_leaves[2], rad64, w.to(torch.float64))
        rgrads = torch.autograd.grad(ref, ref_leaves, gout.double())
        rel = lambda p, q: ((p.double() - q).norm() / q.norm()).item()  # noqa: E731
        bd = torch.zeros(9, 9, dtype=torch.bool, device=dev)
        for lo, hi in ((0, 1), (1, 4), (4, 9)):
            bd[lo:hi, lo:hi] = True
        res = {"rad": (out, grads)}
        if blk3 is not None:
            v = v3_step()
            res["v3"] = (v[0], v[1:])
        for tag, (o, gs) in res.items():
            line = f"[{tag:3s}] out {rel(o, ref):.2e}"
            for name, a, b in zip(names, gs, rgrads):
                if name in ("dwigner", "dwigner_inv"):
                    a, b = a.view(-1, 9, 9)[:, bd], b.view(-1, 9, 9)[:, bd]
                line += f"  {name} {rel(a, b):.2e}"
            print(line + "   (rel err vs fp64)")
        del ref, rgrads, ref_leaves, rad64

    def rad_step(need_grad=True):
        o = blk.apply(leaves[0], ei, leaves[1], leaves[2], leaves[3], graph=graph)
        if not need_grad:
            return (o,)
        return (o,) + torch.autograd.grad(o, leaves, gout)
    again = rad_step()
    print("rad: bitwise reproducible (out + all grads):",
          torch.equal(again[0], out) and all(torch.equal(a, b) for a, b in zip(grads, again[1:])))
    del again
    with torch.no_grad():
        t_rf = cuda_ms(lambda: blk(leaves[0], ei, leaves[1], leaves[2], leaves[3], graph=graph), args.iters)
    t_rb = cuda_ms(rad_step, args.iters)
    msg = f"rad: fwd {t_rf:.3f} ms  fwd+bwd {t_rb:.3f} ms"
    if blk3 is not None:
        with torch.no_grad():
            t_vf = cuda_ms(lambda: v3_step(False), args.iters)
        t_vb = cuda_ms(v3_step, args.iters)
        msg += f"   | v3 + fc3 ({'TF32' if args.tf32 else 'fp32'} F.linear): fwd {t_vf:.3f} ms  fwd+bwd {t_vb:.3f} ms"
    print(msg)


if __name__ == "__main__":
    main()
