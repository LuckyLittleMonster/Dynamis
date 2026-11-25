"""Capture the radial MLP's last hidden layer h [E,128] (input of fc3) + fc3 weight / bias per layer, for the
radial-fold work (NOTES_RAD.md). Same run settings as capture_edge_block.py (uma-s-1p2, merged MoLE, fp32,
TF32 off), so the edge order matches the existing captures; checks h W^T + b against <ref>/layer{i}.pt radial.

    python benchmarks/uma_fused/capture_radial_h.py --system ch4_2k_splited --out <dir> --ref $UMA_CAP2K

<out>/rad{i}.pt : h [E,128] fp32, W [1536,128] fp32, b [1536] fp32
"""
import argparse
import os
import sys
import types

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import profile_uma_breakdown as P  # noqa: E402

from fairchem.core import pretrained_mlip  # noqa: E402
from fairchem.core.units.mlip_unit import InferenceSettings  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_2k_splited")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    settings = InferenceSettings(tf32=False, merge_mole=True, compile=False, activation_checkpointing=False,
                                 external_graph_gen=True)
    pred = pretrained_mlip.get_predict_unit("uma-s-1p2", inference_settings=settings, device="cuda")
    data = P.load_data(args.system, 6.0)
    pred.predict(data.clone().to("cpu"))
    um = pred.model.module.backbone._unified_radial_mlp
    caps = {}

    def tail(self, h, i):
        H = self.hidden_features
        F = torch.nn.functional
        h = F.silu(F.layer_norm(h, (H,), self.ln1_weight[i], self.ln1_bias[i], self.ln_eps))
        h = F.linear(h, self.fc2_weight[i], self.fc2_bias[i])
        h = F.silu(F.layer_norm(h, (H,), self.ln2_weight[i], self.ln2_bias[i], self.ln_eps))
        caps[i] = dict(h=h.detach().clone().cpu(), W=self.fc3_weight[i].detach().clone().cpu(),
                       b=self.fc3_bias[i].detach().clone().cpu())
        return F.linear(h, self.fc3_weight[i], self.fc3_bias[i])

    um.umas_radial_mlp = types.MethodType(tail, um)
    torch.backends.cuda.matmul.allow_tf32 = False
    pred.predict(data.clone())
    for i, c in caps.items():
        torch.save(c, os.path.join(args.out, f"rad{i}.pt"))
        msg = f"layer {i}: h {tuple(c['h'].shape)} W {tuple(c['W'].shape)}"
        if args.ref:
            r = torch.load(os.path.join(args.ref, f"layer{i}.pt"))["radial"].double()
            rr = c["h"].double() @ c["W"].double().T + c["b"].double()
            msg += f"  |h W^T + b - captured radial| rel {((rr - r).norm() / r.norm()).item():.2e}"
            msg += f"  |h| max {c['h'].abs().max().item():.3f} |W| max {c['W'].abs().max().item():.3f}"
        print(msg, flush=True)


if __name__ == "__main__":
    main()
