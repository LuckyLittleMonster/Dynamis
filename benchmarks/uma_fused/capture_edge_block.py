"""Capture real UMA-s edge-wise block inputs/outputs for kernel development.

Runs uma-s-1p2 (merged MoLE, umas_fast_gpu, fp32, TF32 off) on a CH4 system
with a Dynamis radius graph, hooks every block's ``edge_wise`` and saves

    <out>/layer{i}.pt : x [N,9,C], radial [E,6*2C], out [N,9,C], weights
    <out>/graph.pt    : edge_index [2,E], wigner [E,9,9], wigner_inv_env [E,9,9]

then checks dynamis_model.nnp.uma_fused.reference against fairchem.

Usage:
    python benchmarks/uma_fused/capture_edge_block.py --system ch4_16k_splited \
        --out $SCRATCH/uma_capture
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import profile_uma_breakdown as P  # noqa: E402

from fairchem.core import pretrained_mlip  # noqa: E402
from fairchem.core.units.mlip_unit import InferenceSettings  # noqa: E402

from dynamis_model.nnp.uma_fused.reference import (  # noqa: E402
    EdgeBlockWeights,
    edge_block_reference,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_16k_splited")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    settings = InferenceSettings(tf32=False, merge_mole=True, compile=False,
                                 activation_checkpointing=False,
                                 external_graph_gen=True)
    pred = pretrained_mlip.get_predict_unit("uma-s-1p2", inference_settings=settings,
                                            device="cuda")
    data = P.load_data(args.system, 6.0)
    pred.predict(data.clone().to("cpu"))  # lazy init (merge)
    bb = pred.model.module.backbone

    caps = {}
    for i, blk in enumerate(bb.blocks):
        ew = blk.edge_wise
        orig = ew.forward

        def hook(x, x_edge, edge_index, wigner, wigner_inv_envelope, *a,
                 _i=i, _orig=orig, **k):
            out = _orig(x, x_edge, edge_index, wigner, wigner_inv_envelope, *a, **k)
            caps[_i] = dict(x=x.detach().clone(), radial=x_edge.detach().clone(),
                            out=out.detach().clone(),
                            edge_index=edge_index.detach().clone(),
                            wigner=wigner.detach().clone(),
                            wigner_inv_env=wigner_inv_envelope.detach().clone())
            return out

        ew.forward = hook

    torch.backends.cuda.matmul.allow_tf32 = False
    pred.predict(data.clone())
    assert len(caps) == len(bb.blocks), caps.keys()

    g = caps[0]
    torch.save(dict(edge_index=g["edge_index"].cpu(), wigner=g["wigner"].cpu(),
                    wigner_inv_env=g["wigner_inv_env"].cpu()),
               os.path.join(args.out, "graph.pt"))
    E = g["edge_index"].shape[1]
    N = g["x"].shape[0]
    print(f"N={N} E={E} x={tuple(g['x'].shape)} radial={tuple(g['radial'].shape)}")

    for i, c in caps.items():
        assert torch.equal(c["edge_index"], g["edge_index"])
        w = EdgeBlockWeights.from_edgewise(bb.blocks[i].edge_wise)
        torch.save(dict(x=c["x"].cpu(), radial=c["radial"].cpu(), out=c["out"].cpu(),
                        weights={k: getattr(w, k).cpu() for k in
                                 ("W0", "b0", "W1", "W2", "V0", "c0", "V1", "V2")},
                        H=w.H, C=w.C),
                   os.path.join(args.out, f"layer{i}.pt"))

        ref32 = edge_block_reference(c["x"], c["edge_index"], c["wigner"],
                                     c["wigner_inv_env"], c["radial"], w)
        w64 = w.to(torch.float64)
        ref64 = edge_block_reference(c["x"].double(), c["edge_index"],
                                     c["wigner"].double(), c["wigner_inv_env"].double(),
                                     c["radial"].double(), w64)
        o = c["out"]
        rel = lambda a, b: ((a.double() - b.double()).norm() / b.double().norm()).item()
        print(f"layer {i}: |out|={o.norm():.3e}  ref32 vs fairchem {rel(ref32, o):.2e}  "
              f"ref64 vs fairchem {rel(ref64, o):.2e}  ref32 vs ref64 {rel(ref32, ref64):.2e}")
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
