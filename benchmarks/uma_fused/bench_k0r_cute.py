"""CuTe K0r (k0r_cute) vs rad_gemm + K0: correctness (A / R bitwise / rel) and timing.

    python benchmarks/uma_fused/bench_k0r_cute.py --capture $UMA_CAP2K --hcap /mnt/home/hqin1/data/uma_fused/uma_capture_2k_h --layer 1
    python benchmarks/uma_fused/bench_k0r_cute.py --capture $UMA_CAP16K --layer 2      (synthetic h)
"""
import argparse
import os

import torch
import torch.nn.functional as F

import dynamis_model.nnp.uma_fused.reference as R
from dynamis_model.nnp.uma_fused.fused_block_rad import FusedEdgeBlockRad, rad_gemm
from dynamis_model.nnp.uma_fused.fused_block_v3 import _tile_count
from dynamis_model.nnp.uma_fused.k0_rotate import k0
from dynamis_model.nnp.uma_fused import k0r_cute as KC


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


def cmp(name, got, ref, real):
    g, r = got[real].float(), ref[real].float()
    ndiff = (got[real] != ref[real]).sum().item()
    rel = ((g - r).norm() / r.norm()).item()
    print(f"  {name}: rel {rel:.2e}  max abs {(g - r).abs().max().item():.3e}  bitwise-diff {ndiff}/{g.numel()} "
          f"({ndiff / g.numel():.2e})  finite {torch.isfinite(g).all().item()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--hcap", default=None)
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--ctas", type=int, default=0)
    ap.add_argument("--probe", type=int, default=0)
    ap.add_argument("--no-time", action="store_true")
    args = ap.parse_args()
    dev = "cuda"
    g = torch.load(os.path.join(args.capture, "graph.pt"))
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
    ei = g["edge_index"].to(dev)
    E = ei.shape[1]
    torch.manual_seed(1)
    if args.hcap:
        RC = torch.load(os.path.join(args.hcap, f"rad{args.layer}.pt"))
        Wl, bl, h = RC["W"].to(dev).float(), RC["b"].to(dev).float(), RC["h"].to(dev).float().contiguous()
    else:
        Wl = torch.randn(1536, 128, device=dev) / 11.3
        bl = torch.randn(1536, device=dev) * 0.1
        h = F.silu(torch.randn(E, 128, device=dev)).contiguous()
    blk = FusedEdgeBlockRad(w, Wl, bl, dev)
    gr = blk.prepare_graph(ei, g["wigner"].to(dev), g["wigner_inv_env"].to(dev))
    Ep = gr["slot"].numel()
    x16 = L["x"].to(dev).half().reshape(-1, 1152).contiguous()
    real = gr["perm"] >= 0
    r16 = torch.empty(Ep, 1536, device=dev, dtype=torch.float16)
    A0 = torch.empty(Ep, 2304, device=dev, dtype=torch.float16)

    def ref():
        rad_gemm(h, gr["pc"], blk.wt16, blk.bl, r16)
        k0[(Ep // 2,)](x16, gr["src"], gr["tgt"], gr["d"], r16, A0, BE=2, SCALE=1, num_warps=2)
    ref()
    wp, bp = KC.permute_w(Wl, bl)
    nct = args.ctas or torch.cuda.get_device_properties(0).multi_processor_count
    A1 = torch.full((Ep, 2304), float("nan"), device=dev, dtype=torch.float16)
    R1 = torch.full((Ep, 1536), float("nan"), device=dev, dtype=torch.float16)
    cnt = _tile_count(gr)
    src, tgt = gr["src"].contiguous(), gr["tgt"].contiguous()
    run = lambda save=True: KC.k0r_cute(wp, bp, h, gr["pc"], src, tgt, gr["d"], x16, A1, R1 if save else None,
                                         cnt, nct, args.probe)
    run()
    torch.cuda.synchronize()
    print(f"E={E} Ep={Ep} tiles={Ep // 128} ctas={nct} SUBW={KC.SUBW} WST={KC.W_STAGES} REPI={KC.REGS_EPI}")
    cmp("R vs rad_gemm", R1, r16, real)
    cmp("A vs K0", A1, A0, real)
    A2, R2 = A1.clone(), R1.clone()
    run()
    torch.cuda.synchronize()
    print(f"  repro A {torch.equal(A1, A2)} R {torch.equal(R1, R2)}")
    if args.no_time:
        return
    t_ref = ms(ref)
    t_rg = ms(lambda: rad_gemm(h, gr["pc"], blk.wt16, blk.bl, r16))
    t_k0 = ms(lambda: k0[(Ep // 2,)](x16, gr["src"], gr["tgt"], gr["d"], r16, A0, BE=2, SCALE=1, num_warps=2))
    t1 = ms(lambda: run(True))
    t0 = ms(lambda: run(False))
    print(f"  ref rad_gemm+K0 {t_ref:.3f} ms (rad_gemm {t_rg:.3f}, K0 {t_k0:.3f}) | K0r cute save_r {t1:.3f} ms, "
          f"no save {t0:.3f} ms")


if __name__ == "__main__":
    main()
