"""kern agent: A/B timing of S1 / S3 kernel variants (env-configured generators) in ONE process.

    TILE_LOCAL=1 python benchmarks/uma_fused/bench_kern_stages.py --capture $UMA_CAP16K --stage s3 \
        --cfg "NGCU_PF=0" --cfg "NGCU_PF=2" --cfg "NGCU_PF=2 NGCU_CG=1"

Every config: module reloaded with its env, outputs compared BITWISE with the first config, then timed
in interleaved rounds (median over --rounds of n=20 launches): the stage alone, and S1+S2+S3 (realistic L2 state).
"""
import argparse
import importlib
import importlib.util
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_block_fwd import prepare  # noqa: E402
from test_split_bwd import forward_saves, timeit  # noqa: E402

import dynamis_model.nnp.uma_fused.reference as R  # noqa: E402
from dynamis_model.nnp.uma_fused.node_bwd import build_csr  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--max-edges", type=int, default=0)
    ap.add_argument("--stage", choices=("s1", "s3"), default="s3")
    ap.add_argument("--cfg", action="append", default=[])
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    dev = "cuda"
    inp, _, _, E, Ep = prepare(args.capture, args.layer, args.max_edges, no_ref=True, save=False)
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
    x = L["x"].to(dev).float().contiguous()
    N = x.shape[0]
    torch.manual_seed(0)
    dOut = torch.randn(N, 9, w.C, device=dev)
    perm = inp["_perm"].to(dev)
    orig = perm.to(torch.int32).contiguous()
    csr = build_csr(inp["src"], inp["tgt"], perm >= 0, N)
    sz, sg = forward_saves(inp, x, w, Ep)
    r_layout = 1 if inp["r"].dim() == 4 else 0
    W16 = [w.W0.half().contiguous(), w.W1.half().contiguous(), w.W2.half().contiguous()]
    da = [torch.empty(Ep, n, device=dev, dtype=torch.float16) for n in (768, 1024, 512)]
    from dynamis_model.nnp.uma_fused.split_s1 import S1Weights
    import dynamis_model.nnp.uma_fused.split_s1_mma as s1m
    import dynamis_model.nnp.uma_fused.node_geo_cu as ngm
    s1w = S1Weights(w, dev)

    def s2(dh):
        torch.mm(dh[:, :640], W16[0], out=da[0])
        torch.mm(dh[:, 640:1152], W16[1], out=da[1])
        torch.mm(dh[:, 1152:], W16[2], out=da[2])
        return da

    mods = []
    base_env = dict(os.environ)
    for cfg in args.cfg:
        os.environ.clear()
        os.environ.update(base_env)
        for kv in cfg.split():
            k, v = kv.split("=")
            os.environ[k] = v
        spec = importlib.util.find_spec((s1m if args.stage == "s1" else ngm).__name__)
        m = importlib.util.module_from_spec(spec)     # fresh module object per config (own _LIB)
        spec.loader.exec_module(m)
        if args.stage == "s1":
            m._lib()
            f1 = (lambda m=m: m.s1_mma(s1w, sz, sg, inp["dinv"], inp["tgt"], dOut, orig, E))
            f3 = (lambda da: ngm.node_geo_cu(x, inp["d"], da, inp["r"], csr, orig, E, r_layout))
        else:
            m._lib()
            f1 = (lambda: s1m.s1_mma(s1w, sz, sg, inp["dinv"], inp["tgt"], dOut, orig, E))
            f3 = (lambda da, m=m: m.node_geo_cu(x, inp["d"], da, inp["r"], csr, orig, E, r_layout))
        mods.append((cfg, f1, f3))
    os.environ.clear()
    os.environ.update(base_env)

    dh, _ = mods[0][1]()
    s2(dh)
    ref = None
    for cfg, f1, f3 in mods:
        out = f1() if args.stage == "s1" else f3(da)
        out2 = f1() if args.stage == "s1" else f3(da)
        rep = all(torch.equal(a, b) for a, b in zip(out, out2))
        if args.stage == "s1" and "S1M_DHP=1" in cfg:     # stored dh columns permuted: map back to logical order
            idx = torch.tensor(s1m.dh_perm_index(), device=dev)
            dhl = torch.empty_like(out[0])
            dhl[:, idx] = out[0]
            out = (dhl,) + tuple(out[1:])
        if ref is None:
            ref = [o.clone() for o in out]
            same = True
        else:
            same = all(torch.equal(a, b) for a, b in zip(out, ref))
        print(f"[{cfg}] bitwise == cfg0: {same}  run-to-run: {rep}", flush=True)
    del ref
    ts = {cfg: ([], []) for cfg, _, _ in mods}
    for _ in range(args.rounds):
        for cfg, f1, f3 in mods:
            if args.stage == "s1":
                ts[cfg][0].append(timeit(f1))
            else:
                ts[cfg][0].append(timeit(lambda: f3(da)))
            ts[cfg][1].append(timeit(lambda: f3(s2(f1()[0]))))
    tag = args.stage.upper()
    for cfg, _, _ in mods:
        a, b = ts[cfg]
        print(f"[{cfg}] {tag} median {statistics.median(a):.3f} (min {min(a):.3f} max {max(a):.3f}) | "
              f"S1+S2+S3 median {statistics.median(b):.3f} (min {min(b):.3f})", flush=True)


if __name__ == "__main__":
    main()
