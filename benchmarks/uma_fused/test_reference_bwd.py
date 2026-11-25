"""Check reference_bwd.edge_block_backward_reference against torch.autograd (fp64).

    python benchmarks/uma_fused/test_reference_bwd.py --capture $SCRATCH/uma_capture [--max-edges 20000]
"""

import argparse
import os

import torch

import dynamis_model.nnp.uma_fused.reference as R
from dynamis_model.nnp.uma_fused.reference_bwd import edge_block_backward_reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--max-edges", type=int, default=20000)
    args = ap.parse_args()
    dev, dt = "cuda", torch.float64
    g = torch.load(os.path.join(args.capture, "graph.pt"))
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    n = args.max_edges
    ei = g["edge_index"][:, :n].to(dev)
    D = g["wigner"][:n].to(dev, dt)
    Di = g["wigner_inv_env"][:n].to(dev, dt)
    rad = L["radial"][:n].to(dev, dt)
    x = L["x"].to(dev, dt)
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()}).to(dt)
    torch.manual_seed(0)
    dOut = torch.randn(x.shape[0], 9, x.shape[2], device=dev, dtype=dt)

    leaves = [t.clone().requires_grad_(True) for t in (x, D, Di, rad)]
    out = R.edge_block_reference(leaves[0], ei, leaves[1], leaves[2], leaves[3], w)
    auto = torch.autograd.grad(out, leaves, dOut)
    mine = edge_block_backward_reference(x, ei, D, Di, rad, w, dOut)
    for name, a_, m_ in zip(("dx", "dD", "dDinv", "dradial"), auto, mine):
        rel = ((m_ - a_).norm() / a_.norm()).item()
        print(f"{name:8s} rel err vs autograd (fp64): {rel:.2e}   |grad| {a_.norm():.3e}")


if __name__ == "__main__":
    main()
