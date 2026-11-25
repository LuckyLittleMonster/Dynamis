"""Backward part 1 (cute_block_bwd_dz): dOut -> dH = [dgate | dzp M0..M8] vs an fp64 reference.

    TILE_LOCAL=1 python benchmarks/uma_fused/test_bwd_dz.py --capture $SCRATCH/uma_capture [--max-edges N]
"""
import argparse
import os
import sys
import time

import torch
import cutlass.cute as cute

sys.path.insert(0, os.path.dirname(__file__))
from test_block_fwd import ORDER, cu, ilv_alloc, ilv_rows, prepare  # noqa: E402

import dynamis_model.nnp.uma_fused.reference as R  # noqa: E402
from dynamis_model.nnp.uma_fused.cute_block_fwd import block_fwd_host  # noqa: E402
from dynamis_model.nnp.uma_fused.cute_block_bwd_dz import DH_COLS, bwd_dz_host  # noqa: E402


def dh_reference(x, ei, D, Dinv, rad, w, dOut):
    """fp64 [E, 256 + 9H]: [dgate (after sigmoid') | dzp M0..M8]"""
    E, C, H = ei.shape[1], x.shape[2], w.H
    a0, a1, a2 = R.rotate_pack(x, ei[0], ei[1], D, rad)
    h0 = a0 @ w.W0.T + w.b0
    zp = torch.cat((h0[:, 2 * H:].view(E, 3, H), (a1 @ w.W1.T).view(E, 4, H), (a2 @ w.W2.T).view(E, 2, H)), 1)
    sg = torch.sigmoid(h0[:, :2 * H]).view(E, 2, H)
    g = sg[:, list(R.GATE_IDX)]
    dvM = torch.bmm(Dinv.transpose(1, 2), dOut[ei[1]])[:, list(R.M_PERM)]
    dz = torch.cat(((dvM[:, 0:3].reshape(E, -1) @ w.V0).view(E, 3, H),
                    (dvM[:, 3:7].reshape(E, -1) @ w.V1).view(E, 4, H),
                    (dvM[:, 7:9].reshape(E, -1) @ w.V2).view(E, 2, H)), 1)
    s = torch.sigmoid(zp[:, :1])
    dzp = torch.cat((dz[:, :1] * (s * (1 + zp[:, :1] * (1 - s))), dz[:, 1:] * g), 1)
    dsg = torch.zeros_like(sg).index_add_(1, torch.tensor(R.GATE_IDX, device=x.device), dz[:, 1:] * zp[:, 1:])
    return torch.cat(((dsg * sg * (1 - sg)).reshape(E, -1), dzp.reshape(E, -1)), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--max-edges", type=int, default=0)
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--probe", type=int, default=0)
    args = ap.parse_args()
    dev = "cuda"
    inp, _, _, E, Ep = prepare(args.capture, args.layer, args.max_edges, no_ref=True)
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    H, C = L["H"], L["C"]
    w = R.EdgeBlockWeights(H=H, C=C, **{k: v.to(dev) for k, v in L["weights"].items()})
    inp.update(save_z=ilv_alloc(Ep, 9 * H, torch.float16, dev),
               save_g=ilv_alloc(Ep, 2 * H, torch.float16, dev),
               save_v=torch.zeros(Ep, 9 * C, device=dev, dtype=torch.float16))
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    a = tuple(cu(inp[k]) for k in ORDER) + (nsm,)
    fwd = cute.compile(block_fwd_host, *a, 0, True)
    fwd(*a)

    def pad_rows(m, rows=256):
        o = torch.zeros(rows, m.shape[1], device=dev, dtype=torch.float16)
        o[: m.shape[0]] = m.half()
        return o
    x = L["x"].to(dev)
    torch.manual_seed(0)
    dOut = torch.randn(x.shape[0], 9, C, device=dev)
    V1t, V2t, V0t = w.V1.T, w.V2.T, w.V0.T   # [N = in (r,h), K = out (r',c)]
    b = dict(b1a=pad_rows(V1t[:256]), b1b=pad_rows(V1t[256:]), b2a=pad_rows(V2t[:128]), b2b=pad_rows(V2t[128:]),
             b0a=pad_rows(V0t[:256]), b0b=pad_rows(V0t[256:]),
             dout=dOut.half().contiguous(), tgt=inp["tgt"], dinv=inp["dinv"],
             save_z=inp["save_z"], save_g=inp["save_g"],
             dh=ilv_alloc(Ep, DH_COLS, torch.float16, dev),
             dg=ilv_alloc(Ep, 2 * H, torch.float32, dev))
    keys = ("b1a", "b1b", "b2a", "b2b", "b0a", "b0b", "dout", "tgt", "dinv", "save_z", "save_g", "dh", "dg")
    ab = tuple(cu(b[k]) for k in keys) + (nsm,)
    t0 = time.time()
    fn = cute.compile(bwd_dz_host, *ab, args.probe)
    print(f"E={E} tiles={Ep // 128}; compile {time.time() - t0:.1f}s")
    fn(*ab)
    torch.cuda.synchronize()
    perm = inp["_perm"].to(dev)
    valid = perm >= 0
    if not args.no_ref:
        g = torch.load(os.path.join(args.capture, "graph.pt"))
        ei = g["edge_index"].to(dev)
        D, Di, rad = g["wigner"].to(dev), g["wigner_inv_env"].to(dev), L["radial"].to(dev)
        if args.max_edges:
            n = args.max_edges
            ei, D, Di, rad = ei[:, :n], D[:n], Di[:n], rad[:n]
        ref = dh_reference(x.double(), ei, D.double(), Di.double(), rad.double(), w.to(torch.float64), dOut.double())
        got = ilv_rows(b["dh"])[valid].double()
        rf = ref[perm[valid]]
        for name, lo, hi in (("dgate", 0, 256), ("dzp M0", 256, 384), ("dzp M1-2", 384, 640),
                             ("dzp M3-6", 640, 1152), ("dzp M7-8", 1152, 1408), ("all", 0, 1408)):
            d_, r_ = got[:, lo:hi], rf[:, lo:hi]
            print(f"{name:9s} rel err vs fp64: {((d_ - r_).norm() / r_.norm()).item():.2e}")
        del ref
    o1 = b["dh"].clone()
    fn(*ab)
    torch.cuda.synchronize()
    print(f"bitwise reproducible: {torch.equal(o1, b['dh'])}")
    for _ in range(3):
        fn(*ab)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(20):
        fn(*ab)
    e.record()
    torch.cuda.synchronize()
    print(f"bwd part 1 (dOut -> dh): {s.elapsed_time(e) / 20:.3f} ms")


if __name__ == "__main__":
    main()
