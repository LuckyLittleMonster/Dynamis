"""End-to-end UMA-s energy + forces with the fused edge blocks (forward + backward) vs fairchem.

Patches every block's ``edge_wise.forward`` with FusedEdgeBlock.apply (same TF32 eager
settings otherwise), compares energy / forces and times predict().

    python benchmarks/uma_fused/e2e_forces.py --system ch4_16k_splited
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import profile_uma_breakdown as P  # noqa: E402

from fairchem.core import pretrained_mlip  # noqa: E402
from fairchem.core.units.mlip_unit import InferenceSettings  # noqa: E402

from dynamis_model.nnp.uma_fused.fused_block import FusedEdgeBlock  # noqa: E402
from dynamis_model.nnp.uma_fused.fused_block_split import FusedEdgeBlockSplit  # noqa: E402
from dynamis_model.nnp.uma_fused.fused_block_v3 import FusedEdgeBlockV3  # noqa: E402
from dynamis_model.nnp.uma_fused.reference import EdgeBlockWeights  # noqa: E402
from dynamis_model.nnp.uma_fused.fairchem_patches import (  # noqa: E402
    patch_edge_degree_embedding, patch_rms_norm_sh, patch_spectral_atomwise, patch_unified_radial_f16)

PATCH_FFN = os.environ.get("A_FFN", "1") == "1"   # agent A: 2-D gate Linear in SpectralAtomwise (fused model only)
PATCH_RAD16 = os.environ.get("A_RAD16", "0") == "1"   # agent A (experimental): radial fc3 in FP16, FP16 output
PATCH_NORM = os.environ.get("A_NORM", "1") == "1"   # agent A: RMS-norm degree mean w/o GEMV
PATCH_EDE = os.environ.get("A_EDE", "1") == "1"   # agent A: fused Triton edge_degree_embedding scatter (fused model only)
RAD_FOLD = os.environ.get("RAD_FOLD", "0") == "1"  # NOTES_RAD: radial MLP stops at the last hidden h, fc3 folded into the op


def timed(fn, n):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        out = fn()
    torch.cuda.synchronize()
    return out, (time.time() - t0) / n * 1e3


def load(system, compile_, tf32=True):
    settings = InferenceSettings(tf32=tf32, merge_mole=True, compile=compile_, activation_checkpointing=False,
                                 external_graph_gen=True)
    pred = pretrained_mlip.get_predict_unit("uma-s-1p2", inference_settings=settings, device="cuda")
    data = P.load_data(system, 6.0)
    pred.predict(data.clone().to("cpu"))  # lazy init (merge)
    return pred, data


PATHS = {"old": FusedEdgeBlock, "split": FusedEdgeBlockSplit, "v3": FusedEdgeBlockV3}


def patch(pred, use_op, path="v3", cuda_graph=False):
    if PATCH_EDE:
        assert patch_edge_degree_embedding(pred.model.module.backbone.edge_degree_embedding)
    if PATCH_NORM:
        bb = pred.model.module.backbone
        n_ok = sum(patch_rms_norm_sh(m) for m in [bb.norm] + [b.norm_1 for b in bb.blocks] + [b.norm_2 for b in bb.blocks])
        print(f"rms-norm patch: {n_ok} modules")
    if PATCH_RAD16:
        assert patch_unified_radial_f16(pred.model.module.backbone._unified_radial_mlp)
    um = pred.model.module.backbone._unified_radial_mlp
    if RAD_FOLD:
        from dynamis_model.nnp.uma_fused.fused_block_rad import FusedEdgeBlockRad
        from dynamis_model.nnp.uma_fused.fairchem_patches import patch_unified_radial_hidden
        assert path == "v3" and cuda_graph in (False, "cap"), "radial fold: --graph none or cap"
        assert patch_unified_radial_hidden(um)
    for i, blk in enumerate(pred.model.module.backbone.blocks):
        ew = blk.edge_wise
        kw = dict(cuda_graph=cuda_graph) if path == "v3" else {}
        if RAD_FOLD:
            fb = FusedEdgeBlockRad(EdgeBlockWeights.from_edgewise(ew), um.fc3_weight[i], um.fc3_bias[i], "cuda",
                                   cuda_graph=cuda_graph)
        else:
            fb = PATHS[path](EdgeBlockWeights.from_edgewise(ew), "cuda", **kw)

        def fwd(x, x_edge, edge_index, wigner, wigner_inv_envelope, *a, _fb=fb, **k):
            if use_op:
                return _fb.op(x, edge_index, wigner, wigner_inv_envelope, x_edge)
            return _fb.apply(x, edge_index, wigner, wigner_inv_envelope, x_edge)
        ew.forward = fwd
        if PATCH_FFN:
            assert patch_spectral_atomwise(blk.atom_wise)
    if os.environ.get("FP16_PARTS", "default") not in ("off", "none", "0"):   # default ON; fp16 agent (NOTES_FP16.md): 16-bit non-edge GEMMs
        from dynamis_model.nnp.uma_fused.fp16_patches import apply_all
        print(f"fp16 patches: {apply_all(pred)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_16k_splited")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--compile", action="store_true", help="torch.compile both models (fused blocks as custom ops)")
    ap.add_argument("--path", default="v3", choices=tuple(PATHS),
                    help="v3: B4 forward + split backward (default); split: old fwd + split bwd; old: round-1 path")
    ap.add_argument("--no-tf32", action="store_true", help="fairchem in FP32 (Dynamis UMAModel default)")
    ap.add_argument("--graph", default="none", choices=("none", "static", "cap"),
                    help="v3: CUDA-graph the fused op internals (static: per topology; cap: GPU packing at fixed "
                         "capacity, no recompile / recapture on neighbour-list changes)")
    ap.add_argument("--perturb", type=float, default=0.0,
                    help="after timing: displace atoms by N(0, sigma) A, rebuild the neighbour list, time the first "
                         "predicts on the new graph (fairchem and fused) and compare forces")
    ap.add_argument("--epoch", action="store_true",
                    help="declare a static neighbour list (fused_block.set_topology_epoch(0)): no per-predict sync")
    ap.add_argument("--reduce-overhead", action="store_true",
                    help="fairchem's torch.compile(model, dynamic=True) -> mode='reduce-overhead' (cudagraph trees)")
    ap.add_argument("--whole-graph", action="store_true",
                    help="NOTES_HOST: fused predict through graphed_predict.GraphedPredict (one CUDA graph per predict)")
    ap.add_argument("--pad", type=float, default=1.01, help="--whole-graph: edge padding headroom (0 = no padding)")
    ap.add_argument("--pad-atoms", type=float, default=0.0,
                    help="--whole-graph: atom padding headroom N_cap = pad_atoms * N (ghost atoms, NOTES_NPAD; 0 = off)")
    args = ap.parse_args()
    if args.reduce_overhead:
        import functools
        _tc = torch.compile
        torch.compile = functools.wraps(_tc)(lambda *a, **k: _tc(*a, **{**k, "mode": "reduce-overhead"}))
    tf32 = not args.no_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    mode = ("compiled" if args.compile else "eager") + ("" if tf32 else ", FP32")
    pred, data = load(args.system, args.compile, tf32)
    print(f"{args.system}: N={data.pos.shape[0]} E={data.edge_index.shape[1]}  mode={mode}")

    def runner(p_):
        def run():
            o = p_.predict(data.clone())
            return o["energy"].detach().clone(), o["forces"].detach().clone()
        return run

    run0 = runner(pred)
    (e0, f0), t0 = timed(run0, args.iters)
    e0b, f0b = run0()
    print(f"fairchem forces bitwise reproducible: {torch.equal(f0, f0b)}  (rel diff run-to-run "
          f"{((f0b - f0).norm() / f0.norm()).item():.2e})")
    print(f"fairchem ({mode}) : {t0:8.2f} ms / predict  E = {e0.item():.6f}")

    pred1, _ = load(args.system, args.compile, tf32)
    patch(pred1, use_op=args.compile, path=args.path,
          cuda_graph={"none": False, "static": True, "cap": "cap"}[args.graph])
    if args.epoch:
        from dynamis_model.nnp.uma_fused.fused_block import set_topology_epoch
        set_topology_epoch(0)
    if args.whole_graph:
        from dynamis_model.nnp.uma_fused.graphed_predict import GraphedPredict
        gp = GraphedPredict(pred1, pad=args.pad or None, pad_atoms=args.pad_atoms or None)

        class _GP:   # predict()-like adaptor
            def predict(self, d):
                return gp(d)
        pred1 = _GP()
    run = runner(pred1)
    t_c = time.time()
    e1, f1 = run()
    torch.cuda.synchronize()
    print(f"first fused predict (packing + kernel compile): {time.time() - t_c:.1f} s")
    (e1, f1), t1 = timed(run, args.iters)
    e2, f2 = run()
    rel = lambda a, b: ((a.double() - b.double()).norm() / b.double().norm()).item()  # noqa: E731
    print(f"fused edge blocks [{args.path}{' graph=' + args.graph if args.graph != 'none' else ''}{' epoch' if args.epoch else ''}{' WHOLE-GRAPH pad=' + str(args.pad) + (' pad_atoms=' + str(args.pad_atoms) if args.pad_atoms else '') if args.whole_graph else ''}] ({mode}): {t1:8.2f} ms / predict  E = {e1.item():.6f}")
    print(f"energy rel diff {abs(e1.item() - e0.item()) / abs(e0.item()):.2e} (abs {abs(e1.item() - e0.item()):.3e} eV)")
    print(f"forces rel diff {rel(f1, f0):.2e}  max abs {(f1 - f0).abs().max().item():.3e} eV/A  "
          f"|F| rms {f0.pow(2).mean().sqrt().item():.3e}")
    print(f"forces bitwise reproducible: {torch.equal(f1, f2)}   speedup {t0 / t1:.2f}x")
    ref = os.environ.get("FP32REF")   # fp16 agent: fairchem eager FP32 reference (make_fp32_ref.py)
    if ref and os.path.exists(ref):
        r = torch.load(ref)
        er, fr = r["energy"].to(e1.device), r["forces"].to(f1.device)
        for nm, (ee, ff) in (("fairchem TF32", (e0, f0)), ("fused", (e1, f1))):
            print(f"vs FP32 ref [{nm}]: E abs {abs(ee.item() - er.item()):.3e} eV  forces rel {rel(ff, fr):.2e}  "
                  f"max abs {(ff.double() - fr.double()).abs().max().item():.3e} eV/A")
    if args.perturb > 0:
        from dynamis_state import radius_graph_pbc_cuda
        gen = torch.Generator(device="cpu").manual_seed(3)
        d2 = data.clone()
        d2.pos = data.pos + args.perturb * torch.randn(data.pos.shape, generator=gen).to(data.pos.device)
        n = d2.pos.shape[0]
        with torch.no_grad():
            ei2, off2, _ = radius_graph_pbc_cuda(data=type("Data", (object,), {
                "pos": d2.pos, "cell": data.cell, "natoms": [n], "pbc": data.pbc})(), radius=6.0,
                max_num_neighbors_threshold=0, enforce_max_neighbors_strictly=False)
        d2.edge_index, d2.cell_offsets = ei2, off2
        d2.nedges = torch.tensor([ei2.shape[1]], dtype=torch.long, device=ei2.device)
        print(f"perturbed (sigma {args.perturb} A): E {data.edge_index.shape[1]} -> {ei2.shape[1]}")
        if args.epoch:
            from dynamis_model.nnp.uma_fused.fused_block import set_topology_epoch
            set_topology_epoch(1)
        res = {}
        for name, p_ in (("fairchem", pred), ("fused", pred1)):
            ts = []
            for k in range(3):
                torch.cuda.synchronize()
                t_ = time.time()
                o = p_.predict(d2.clone())
                torch.cuda.synchronize()
                ts.append((time.time() - t_) * 1e3)
            res[name] = o["forces"].detach().clone()
            _, tt = timed(lambda: p_.predict(d2.clone()), args.iters)
            print(f"{name}: predicts after the neighbour-list change {', '.join(f'{t:.1f}' for t in ts)} ms; "
                  f"steady {tt:.2f} ms")
        print(f"perturbed forces rel diff fused vs fairchem {rel(res['fused'], res['fairchem']):.2e}")
    try:
        from dynamis_model.nnp.uma_fused.fused_block_v3 import GEO_STATS
        print(f"ffn patch {PATCH_FFN}  rad16 {PATCH_RAD16}  ede patch {PATCH_EDE}  rad fold {RAD_FOLD}  geo cache {GEO_STATS}")
    except ImportError:
        pass
    if os.environ.get("PROFILE"):
        from torch.profiler import ProfilerActivity, profile
        for name, r in (("fairchem", run0), ("fused", run)):
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                r()
                torch.cuda.synchronize()
            print(f"===== {name}")
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=int(os.environ["PROFILE"])))


if __name__ == "__main__":
    main()
