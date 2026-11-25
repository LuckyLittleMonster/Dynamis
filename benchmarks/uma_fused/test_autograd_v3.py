"""Library entry points vs fp64 autograd (reference block), contract v3 integration test.

    python benchmarks/uma_fused/test_autograd_v3.py --capture $UMA_CAP2K --layer 1 [--path v3|split|old] [--no-ref] [--op]

--path v3    FusedEdgeBlockV3 (B4 forward K0/K1/K2t + split backward)   [default]
--path split FusedEdgeBlockSplit (old CuTe forward with save_v + split backward)
--path old   FusedEdgeBlock (old forward + old backward)
--op         also run the torch.library custom-op path (blk.op) and check it is bitwise == blk.apply
Also checks pack_node_tiles == test_block_fwd_v3.node_tiles_local (TILE_LOCAL=1) on this graph.
"""
import argparse
import os
import sys

import torch

import dynamis_model.nnp.uma_fused.reference as R
from dynamis_model.nnp.uma_fused.fused_block import FusedEdgeBlock, pack_node_tiles
from dynamis_model.nnp.uma_fused.fused_block_split import FusedEdgeBlockSplit
from dynamis_model.nnp.uma_fused.fused_block_v3 import FusedEdgeBlockV3

sys.path.insert(0, os.path.dirname(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--path", default="v3", choices=("v3", "split", "old"))
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--op", action="store_true")
    ap.add_argument("--check-pack", action="store_true")
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    dev = "cuda"
    g = torch.load(os.path.join(args.capture, "graph.pt"))
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
    ei = g["edge_index"].to(dev)
    if args.check_pack:
        from test_block_fwd_v3 import node_tiles_local
        p1, s1, t1 = pack_node_tiles(ei[1])
        p2, s2, t2 = node_tiles_local(ei[1])
        n1 = t1.shape[0]
        same = (torch.equal(p1, p2[: p1.numel()]) and torch.equal(s1, s2[: s1.numel()]) and torch.equal(t1, t2[:n1])
                and bool((p2[p1.numel():] == -1).all()) and bool((t2[n1:] == -1).all()))
        print(f"pack_node_tiles == node_tiles_local (up to even padding): {same}  tiles {n1} / {t2.shape[0]}")
    leaves = [t.to(dev).float().clone().requires_grad_(True)
              for t in (L["x"], g["wigner"], g["wigner_inv_env"], L["radial"])]
    cls = {"v3": FusedEdgeBlockV3, "split": FusedEdgeBlockSplit, "old": FusedEdgeBlock}[args.path]
    blk = cls(w, dev)
    graph = blk.prepare_graph(ei, *[t.detach() for t in leaves[1:]])
    print(f"path {args.path}: E={ei.shape[1]} Ep={graph['slot'].numel()} tiles={graph['slot'].numel() // 128}")
    out = blk.apply(leaves[0], ei, leaves[1], leaves[2], leaves[3], graph=graph)
    torch.manual_seed(0)
    gout = torch.randn_like(out)
    grads = torch.autograd.grad(out, leaves, gout)
    if not args.no_ref:
        ref_leaves = [t.detach().double().clone().requires_grad_(True) for t in leaves]
        ref = R.edge_block_reference(ref_leaves[0], ei, ref_leaves[1], ref_leaves[2], ref_leaves[3], w.to(torch.float64))
        rgrads = torch.autograd.grad(ref, ref_leaves, gout.double())
        rel = lambda p, q: ((p.double() - q).norm() / q.norm()).item()  # noqa: E731
        print(f"out          rel err vs fp64: {rel(out, ref):.2e}")
        bd = torch.zeros(9, 9, dtype=torch.bool, device=dev)
        for lo, hi in ((0, 1), (1, 4), (4, 9)):
            bd[lo:hi, lo:hi] = True
        for name, a, b in zip(("dx", "dwigner", "dwigner_inv", "dradial"), grads, rgrads):
            if name in ("dwigner", "dwigner_inv"):
                a, b = a.view(-1, 9, 9)[:, bd], b.view(-1, 9, 9)[:, bd]
            print(f"{name:12s} rel err vs fp64 autograd: {rel(a, b):.2e}")
        del ref, rgrads, ref_leaves

    def step():
        o = blk.apply(leaves[0], ei, leaves[1], leaves[2], leaves[3], graph=graph)
        return (o,) + torch.autograd.grad(o, leaves, gout)
    again = step()
    print("bitwise reproducible (out + all grads):",
          torch.equal(again[0], out) and all(torch.equal(a, b) for a, b in zip(grads, again[1:])))
    if args.op:
        o = blk.op(leaves[0], ei, leaves[1], leaves[2], leaves[3])
        gop = torch.autograd.grad(o, leaves, gout)
        print("custom-op path bitwise == apply (out + grads):",
              torch.equal(o, out) and all(torch.equal(a, b) for a, b in zip(grads, gop)))

    def tm(fn, n):
        for _ in range(3):
            fn()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        for _ in range(n):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / n
    with torch.no_grad():
        tf = tm(lambda: blk.apply(leaves[0], ei, leaves[1], leaves[2], leaves[3], graph=graph), args.iters)
    print(f"forward only (with save, no_grad): {tf:.3f} ms")
    for rep in range(2):
        print(f"fwd+bwd step via autograd: {tm(step, args.iters):.3f} ms")


if __name__ == "__main__":
    main()
