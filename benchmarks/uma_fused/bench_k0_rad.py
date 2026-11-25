"""Kernel-level timing: K0 (packed FP16 radial) vs K0r (radial folded, k0_rad.k0r) vs the pieces of the fold backward.

    python benchmarks/uma_fused/bench_k0_rad.py --capture $UMA_CAP16K --hcap <dir with rad{L}.pt> [--module k0_rad]
"""
import argparse
import importlib
import os

import torch
import torch.nn.functional as F

import dynamis_model.nnp.uma_fused.reference as R
from dynamis_model.nnp.uma_fused.fused_block_rad import FusedEdgeBlockRad, dh_gemm, rad_gemm
from dynamis_model.nnp.uma_fused.glue_kernels import gather_cast_f16
from dynamis_model.nnp.uma_fused.k0_rotate import k0


def ms(fn, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(3):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            fn()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) / iters)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--hcap", required=True)
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--module", default="dynamis_model.nnp.uma_fused.k0_rad")
    ap.add_argument("--cfgs", default="64:8,64:4,128:8,128:16", help="K0r BE:NW list ( = skip)")
    ap.add_argument("--rg", default="128:128:8,128:256:8,64:128:4,128:64:4,64:256:8", help="rad_gemm BM:BN:NW list")
    args = ap.parse_args()
    dev = "cuda"
    g = torch.load(os.path.join(args.capture, "graph.pt"))
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    RC = torch.load(os.path.join(args.hcap, f"rad{args.layer}.pt"))
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
    ei = g["edge_index"].to(dev)
    E = ei.shape[1]
    Wl, bl = RC["W"].to(dev).float(), RC["b"].to(dev).float()
    torch.manual_seed(1)
    h = RC["h"].to(dev).float() if RC["h"].shape[0] == E else F.silu(torch.randn(E, 128, device=dev))
    blk = FusedEdgeBlockRad(w, Wl, bl, dev)
    gr = blk.prepare_graph(ei, g["wigner"].to(dev), g["wigner_inv_env"].to(dev))
    Ep = gr["slot"].numel()
    x16 = L["x"].to(dev).half().reshape(-1, 1152).contiguous()
    rad = F.linear(h, Wl, bl)
    r16 = gather_cast_f16(rad, gr["pc"])
    A0 = torch.empty(Ep, 2304, device=dev, dtype=torch.float16)
    A1 = torch.empty_like(A0)
    rs = torch.empty(Ep, 1536, device=dev, dtype=torch.float16)
    t = ms(lambda: k0[(Ep // 2,)](x16, gr["src"], gr["tgt"], gr["d"], r16, A0, BE=2, SCALE=1, num_warps=2))
    print(f"E={E} Ep={Ep}  K0 (packed FP16 radial) {t:.3f} ms")
    for be, nw in ((16, 4), (32, 4), (64, 4), (64, 8)):   # diagnostic: K0's own cost at K0r-sized tiles
        print(f"  K0 BE={be} nw={nw}: {ms(lambda: k0[(Ep // be,)](x16, gr['src'], gr['tgt'], gr['d'], r16, A0, BE=be, SCALE=1, num_warps=nw)):.3f} ms")
    print(f"  fc3 F.linear TF32 {ms(lambda: F.linear(h, Wl, bl)):.3f} ms   gather_cast {ms(lambda: gather_cast_f16(rad, gr['pc'])):.3f} ms")
    mod = importlib.import_module(args.module)
    for cfg in [c for c in args.cfgs.split(",") if c]:
        BE, NW = (int(v) for v in cfg.split(":"))
        for sr in (0, 1):
            def run():
                mod.k0r[(Ep // BE,)](x16, gr["src"], gr["tgt"], gr["d"], h, gr["pc"], blk.wt16, blk.bl, A1, rs,
                                     BE=BE, SAVE_R=sr, num_warps=NW)
            try:
                t = ms(run)
            except Exception as ex:  # noqa: BLE001
                print(f"  K0r BE={BE} nw={NW} save_r={sr}: FAILED {type(ex).__name__}: {str(ex)[:200]}")
                continue
            real = gr["perm"] >= 0
            err = ((A1[real].float() - A0[real].float()).norm() / A0[real].float().norm()).item()
            print(f"  K0r BE={BE} nw={NW} save_r={sr}: {t:.3f} ms   |A - A_K0| rel {err:.2e}")
    for bm, bn, nw in [tuple(int(v) for v in c.split(":")) for c in args.rg.split(",") if c]:
        try:
            t = ms(lambda: rad_gemm(h, gr["pc"], blk.wt16, blk.bl, rs, None, bm, bn, nw))
            real = gr["perm"] >= 0
            err = ((rs[real].float() - r16[real].float()).norm() / r16[real].float().norm()).item()
            print(f"  rad_gemm BM={bm} BN={bn} nw={nw}: {t:.3f} ms  |r16 - FP16(fc3)| rel {err:.2e}")
        except Exception as ex:  # noqa: BLE001
            print(f"  rad_gemm BM={bm} BN={bn} nw={nw}: FAILED {str(ex)[:150]}")
    dr16 = torch.randn(Ep, 1536, device=dev).half()
    orig = gr["perm"].to(torch.int32).contiguous()
    for bm, bk, nw in ((128, 64, 8), (128, 32, 4), (64, 64, 4), (128, 128, 8)):
        try:
            print(f"  dh_gemm BM={bm} BK={bk} nw={nw}: {ms(lambda: dh_gemm(dr16, blk.wl16, orig, E, bm, bk, nw)):.3f} ms")
        except Exception as ex:  # noqa: BLE001
            print(f"  dh_gemm BM={bm} BK={bk} nw={nw}: FAILED {str(ex)[:150]}")
    dr32 = torch.randn(E, 1536, device=dev)
    print(f"  ref: fc3 bwd TF32 dX = dr32 @ W: {ms(lambda: dr32 @ Wl):.3f} ms;  cuBLAS FP16 [Ep,1536]x[1536,128]: "
          f"{ms(lambda: dr16 @ blk.wl16):.3f} ms;  addmm r16 recompute: "
          f"{ms(lambda: torch.addmm(blk.bl16, h.index_select(0, gr['pc']).half(), blk.wt16)):.3f} ms")


if __name__ == "__main__":
    main()
