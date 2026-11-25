"""FusedEdgeBlock (autograd) vs fp64 autograd through the reference block.

    python benchmarks/uma_fused/test_autograd.py --capture $SCRATCH/uma_capture_2k [--layer 1]
"""
import argparse
import os
import time

import torch

import dynamis_model.nnp.uma_fused.reference as R
from dynamis_model.nnp.uma_fused.fused_block import FusedEdgeBlock
from dynamis_model.nnp.uma_fused.fused_block_split import FusedEdgeBlockSplit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--split", action="store_true", help="round-2 split backward")
    ap.add_argument("--no-ref", action="store_true")
    args = ap.parse_args()
    dev = "cuda"
    g = torch.load(os.path.join(args.capture, "graph.pt"))
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
    ei = g["edge_index"].to(dev)
    leaves = [t.to(dev).float().clone().requires_grad_(True)
              for t in (L["x"], g["wigner"], g["wigner_inv_env"], L["radial"])]
    blk = (FusedEdgeBlockSplit if args.split else FusedEdgeBlock)(w, dev)
    graph = blk.prepare_graph(ei, *[t.detach() for t in leaves[1:]])
    out = blk.apply(leaves[0], ei, leaves[1], leaves[2], leaves[3], graph=graph)
    torch.manual_seed(0)
    gout = torch.randn_like(out)
    grads = torch.autograd.grad(out, leaves, gout)
    if not args.no_ref:
        ref_leaves = [t.detach().double().clone().requires_grad_(True) for t in leaves]
        ref = R.edge_block_reference(ref_leaves[0], ei, ref_leaves[1], ref_leaves[2], ref_leaves[3], w.to(torch.float64))
        rgrads = torch.autograd.grad(ref, ref_leaves, gout.double())
        rel = lambda p, q: ((p.double() - q).norm() / q.norm()).item()  # noqa: E731
        print(f"out      rel err vs fp64: {rel(out, ref):.2e}")
        bd = torch.zeros(9, 9, dtype=torch.bool, device=dev)
        for lo, hi in ((0, 1), (1, 4), (4, 9)):
            bd[lo:hi, lo:hi] = True
        for name, a, b in zip(("dx", "dwigner", "dwigner_inv", "dradial"), grads, rgrads):
            if name in ("dwigner", "dwigner_inv"):
                a, b = a.view(-1, 9, 9)[:, bd], b.view(-1, 9, 9)[:, bd]
            print(f"{name:12s} rel err vs fp64 autograd: {rel(a, b):.2e}")

    def step():
        o = blk.apply(leaves[0], ei, leaves[1], leaves[2], leaves[3], graph=graph)
        return torch.autograd.grad(o, leaves, gout)
    again = step()
    print("bitwise reproducible (all grads):", all(torch.equal(a, b) for a, b in zip(grads, again)))
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    st = blk._fwd_state_probe = None
    fw = lambda: blk.apply(leaves[0], ei, leaves[1], leaves[2], leaves[3], graph=graph)  # noqa: E731
    for _ in range(3):
        fw()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        fw()
    torch.cuda.synchronize()
    tf = (time.time() - t0) / 10 * 1e3
    print(f"forward only (with save): {tf:.2f} ms")
    t0 = time.time()
    for _ in range(10):
        step()
    torch.cuda.synchronize()
    print(f"fused fwd+bwd via autograd (incl. host unpack): {(time.time() - t0) / 10 * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
