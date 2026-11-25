"""Where does one UMA energy+force evaluation spend its GPU time? (single GPU)

Loads the real checkpoint through fairchem (merged MoLE, umas_fast_gpu
backend, external graph like Dynamis), tags every sub-step of the backbone
with ``record_function``, and attributes each CUDA kernel -- including the
backward (force) kernels -- to the forward sub-step it belongs to. Backward
kernels are mapped back through autograd sequence numbers.

The neighbor list is built outside the timed region (Dynamis builds it with
``radius_graph_pbc_cuda``; see bench_radius_graph_ch4.py for that cost).

Usage:
    python benchmarks/profile_uma_breakdown.py --system ch4_16k_splited
    python benchmarks/profile_uma_breakdown.py --system ch4_16k_splited --no-tf32
    python benchmarks/profile_uma_breakdown.py --system ch4_16k_splited --compile
"""

import argparse
import functools
import time
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile, record_function

import _ch4_io

from fairchem.core import pretrained_mlip
from fairchem.core.datasets.atomic_data import AtomicData
from fairchem.core.units.mlip_unit import InferenceSettings

# Region names, in the order they are printed.
REGIONS = [
    "wigner: rotmat + D(l) (quaternion)",
    "wigner: prepare/permute",
    "embed: charge/spin/dataset",
    "embed: atom",
    "embed: edge degree",
    "radial MLP (per layer, precomputed)",
    "edge: gather+rotate+pack (triton)",
    "edge: SO2 conv1 GEMMs",
    "edge: gate activation",
    "edge: SO2 conv2 GEMMs",
    "edge: rotate back+envelope+scatter (triton)",
    "node: RMSNorm x2",
    "node: SO3 FFN (atomwise)",
    "node: balance channels",
    "head: energy MLP + reduce",
    "graph: edge vectors / misc",
]


def tag(fn, name):
    @functools.wraps(fn)
    def wrapper(*a, **k):
        with record_function(name):
            return fn(*a, **k)

    return wrapper


def instrument(model):
    bb = model.backbone
    bb._get_rotmat_and_wigner = tag(bb._get_rotmat_and_wigner, REGIONS[0])
    bb.csd_embedding = tag(bb.csd_embedding, REGIONS[2])
    bb.sphere_embedding.forward = tag(bb.sphere_embedding.forward, REGIONS[3])
    bb.edge_degree_embedding.forward = tag(
        bb.edge_degree_embedding.forward, REGIONS[4]
    )
    if hasattr(bb, "balance_channels"):
        bb.balance_channels = tag(bb.balance_channels, REGIONS[13])
    bb._generate_graph = tag(bb._generate_graph, REGIONS[15])

    backends = {id(bb.backend): bb.backend}
    for blk in bb.blocks:
        backends[id(blk.edge_wise.backend)] = blk.edge_wise.backend
    for be in backends.values():
        be.prepare_wigner = tag(be.prepare_wigner, REGIONS[1])
        be.get_layer_radial_emb = tag(be.get_layer_radial_emb, REGIONS[5])
        if hasattr(be, "fused_node_to_edge_conv1_pack"):
            be.fused_node_to_edge_conv1_pack = tag(
                be.fused_node_to_edge_conv1_pack, REGIONS[6]
            )
            be.fused_conv2_inv_edge_to_node = tag(
                be.fused_conv2_inv_edge_to_node, REGIONS[10]
            )
        # non-fused path
        be.node_to_edge_wigner_permute = tag(be.node_to_edge_wigner_permute, REGIONS[6])
        be.permute_wigner_inv_edge_to_node = tag(
            be.permute_wigner_inv_edge_to_node, REGIONS[10]
        )
    for blk in bb.blocks:
        ew = blk.edge_wise
        for attr in ("gemms_from_packed", "forward"):
            if hasattr(ew.so2_conv_1, attr):
                setattr(ew.so2_conv_1, attr,
                        tag(getattr(ew.so2_conv_1, attr), REGIONS[7]))
        for attr in ("gemms_to_buffers", "forward"):
            if hasattr(ew.so2_conv_2, attr):
                setattr(ew.so2_conv_2, attr,
                        tag(getattr(ew.so2_conv_2, attr), REGIONS[9]))
        ew.act.forward = tag(ew.act.forward, REGIONS[8])
        blk.norm_1.forward = tag(blk.norm_1.forward, REGIONS[11])
        blk.norm_2.forward = tag(blk.norm_2.forward, REGIONS[11])
        blk.atom_wise.forward = tag(blk.atom_wise.forward, REGIONS[12])
    bb.norm.forward = tag(bb.norm.forward, REGIONS[11])
    for h in model.output_heads.values():
        h.forward = tag(h.forward, REGIONS[14])


def load_data(name, cutoff):
    """CH4 system + neighbor list from Dynamis' radius_graph_pbc_cuda,
    packed into AtomicData exactly as dynamis_model.nnp.uma.UMAModel does."""
    from ase.io import read
    from dynamis_state import radius_graph_pbc_cuda

    path = _ch4_io.find(name, _ch4_io.data_dir())
    assert path and path.endswith(".xyz"), f"need {name}.xyz"
    atoms = read(path)
    dev = torch.device("cuda")
    pos = torch.tensor(atoms.get_positions(), dtype=torch.float32, device=dev)
    z = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long, device=dev)
    cell = torch.tensor(atoms.cell.array, dtype=torch.float32, device=dev)[None]
    pbc = torch.tensor([atoms.pbc.tolist()], device=dev)
    n = pos.shape[0]
    with torch.no_grad():
        edge_index, cell_offsets, _ = radius_graph_pbc_cuda(
            data=type("Data", (object,), {
                "pos": pos, "cell": cell, "natoms": [n], "pbc": pbc})(),
            radius=cutoff,
            max_num_neighbors_threshold=0,
            enforce_max_neighbors_strictly=False,
        )
    lng = dict(dtype=torch.long, device=dev)
    data = AtomicData(
        pos, z, cell, pbc,
        torch.tensor([n], **lng),
        edge_index,
        cell_offsets,   # fairchem convention (was -cell_offsets: dropped every periodic-image edge)
        torch.tensor([edge_index.shape[1]], **lng),
        torch.zeros(1, **lng),          # charge
        torch.ones(1, **lng),           # spin
        torch.zeros(n, **lng),          # fixed
        torch.zeros(n, **lng),          # tags
        dataset=["omol"],
    )
    print(f"neighbor list (radius_graph_pbc_cuda, untimed): "
          f"{edge_index.shape[1]} edges, {edge_index.shape[1]/n:.1f}/atom")
    return data


def attribute(prof):
    """Return {(region, 'fwd'|'bwd'): us} from a finished profile."""
    events = prof.events()
    region_set = set(REGIONS)

    def fwd_region(ev):
        e = ev
        while e is not None:
            if e.name in region_set:
                return e.name
            e = e.cpu_parent
        return None

    def bwd_seq(ev):
        e = ev
        while e is not None:
            if e.name.startswith("autograd::engine::evaluate_function"):
                if e.sequence_nr >= 0:
                    return e.sequence_nr
                for c in e.cpu_children:
                    if c.sequence_nr >= 0:
                        return c.sequence_nr
                return -2
            e = e.cpu_parent
        return None

    seq2region = {}
    for ev in events:
        if ev.sequence_nr >= 0 and bwd_seq(ev) is None:
            r = fwd_region(ev)
            if r is not None:
                seq2region.setdefault(ev.sequence_nr, r)

    out = defaultdict(float)
    dbg = defaultdict(float)
    per_kernel = defaultdict(float)
    for ev in events:
        t = ev.self_device_time_total
        if t <= 0:
            continue
        if ev.device_type != torch.autograd.DeviceType.CPU and not ev.is_user_annotation:
            out[("__all_kernels__", "")] += t
        if ev.is_user_annotation or ev.device_type != torch.autograd.DeviceType.CPU:
            dbg[("skip", ev.name, str(ev.device_type), ev.is_user_annotation)] += t
            continue
        seq = bwd_seq(ev)
        if seq is None:
            r = fwd_region(ev)
            if r is None:
                dbg[("unattr", ev.name, str(ev.device_type), ev.is_user_annotation)] += t
            out[(r or "unattributed", "fwd")] += t
            for k in ev.kernels:
                per_kernel[(r or "unattributed", "fwd", k.name)] += k.duration
        else:
            out[(seq2region.get(seq, "unattributed"), "bwd")] += t
            for k in ev.kernels:
                per_kernel[(seq2region.get(seq, "unattributed"), "bwd", k.name)] += k.duration
    import os
    if os.environ.get("PROF_DEBUG"):
        for k, v in sorted(dbg.items(), key=lambda kv: -kv[1])[:25]:
            print(f"  DBG {v/1e3:8.2f} ms  {k}")
    out["__per_kernel__"] = per_kernel
    return out


def gemm_report(prof):
    """Achieved throughput of matmul-family ops (flops from the profiler)."""
    flops = 0.0
    t = 0.0
    shapes = defaultdict(lambda: [0.0, 0.0, 0])
    for ev in prof.events():
        if ev.device_type != torch.autograd.DeviceType.CPU or not ev.flops:
            continue
        if not any(k in ev.name for k in ("mm", "matmul", "linear", "bmm")):
            continue
        dt_us = ev.device_time_total
        flops += ev.flops
        t += dt_us
        key = (ev.name, str(ev.input_shapes)[:70])
        shapes[key][0] += ev.flops
        shapes[key][1] += dt_us
        shapes[key][2] += 1
    if t:
        print(f"GEMM ops: {flops/1e12:.2f} TFLOP in {t/1e3:.1f} ms "
              f"=> {flops/(t*1e-6)/1e12:.0f} TFLOP/s achieved")
        for (n, sh), (f, tt, c) in sorted(shapes.items(), key=lambda kv: -kv[1][1])[:8]:
            print(f"   {tt/1e3:6.2f} ms {f/(tt*1e-6)/1e12:6.0f} TFLOP/s x{c:<3d} {n} {sh}")


def kernel_category(name: str) -> str:
    n = name.lower()
    if n.startswith("wigner_"):
        return "UMA triton: rotate/pack (fwd+bwd)"
    if any(k in n for k in ("gemm", "nvjet", "cublas", "cutlass", "magma")):
        return "GEMM (cuBLAS/CUTLASS)"
    if any(k in n for k in ("indexfunc", "index_put", "indexing_backward",
                            "scatter", "index_add")):
        return "scatter / index_add (atomics)"
    if any(k in n for k in ("gather", "indexselect", "index_select")):
        return "gather / index_select"
    if n.startswith("triton_"):
        return "inductor fused (elementwise/reduce)"
    if any(k in n for k in ("cat", "copy", "memcpy", "memset", "fill")):
        return "copy / cat / fill"
    if "norm" in n:
        return "layer/rms norm"
    return "other"


def compiled_breakdown(step, dt):
    for _ in range(2):
        step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    cats = defaultdict(float)
    kern = defaultdict(float)
    for ev in prof.key_averages():
        t = ev.self_device_time_total
        if t <= 0 or ev.is_user_annotation:
            continue
        cats[kernel_category(ev.key)] += t
        kern[ev.key] += t
    total = sum(cats.values())
    print(f"\nGPU kernel time {total/1e3:.1f} ms (= {100*total/1e3/(dt*1e3):.0f}% "
          f"of wall)")
    for c, t in sorted(cats.items(), key=lambda kv: -kv[1]):
        print(f"  {c:<40s} {t/1e3:8.2f} ms {100*t/total:5.1f}%")
    print("top kernels:")
    for k, t in sorted(kern.items(), key=lambda kv: -kv[1])[:20]:
        print(f"  {t/1e3:7.2f} ms {100*t/total:5.1f}%  {k[:100]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_16k_splited")
    ap.add_argument("--model", default="uma-s-1p2")
    ap.add_argument("--no-tf32", action="store_true")
    ap.add_argument("--compile", action="store_true",
                    help="time torch.compile'd model (no per-region breakdown)")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--no-merge-mole", action="store_true",
                    help="keep MoLE experts unmerged (forces 'general' backend)")
    ap.add_argument("--execution-mode", default=None,
                    help="general | umas_fast_pytorch | umas_fast_gpu "
                         "(default: fairchem picks umas_fast_gpu when allowed)")
    ap.add_argument("--activation-checkpointing", action="store_true",
                    help="fairchem edge-chunk activation checkpointing "
                         "(off in Dynamis' 'default'/'turbo' settings)")
    ap.add_argument("--top-kernels", type=int, default=0,
                    help="list the top kernels of the N most expensive regions")
    args = ap.parse_args()

    settings = InferenceSettings(
        tf32=not args.no_tf32,
        merge_mole=not args.no_merge_mole,
        execution_mode=args.execution_mode,
        compile=args.compile,
        activation_checkpointing=args.activation_checkpointing,
        external_graph_gen=True,
    )
    pred = pretrained_mlip.get_predict_unit(
        args.model, inference_settings=settings, device="cuda"
    )
    cutoff = pred.model.module.backbone.cutoff
    data = load_data(args.system, cutoff)
    natoms = int(data.natoms)

    def step():
        return pred.predict(data.clone())

    # lazy init (MoLE merge, + compile) runs before the model is moved to
    # the GPU, so feed it a host copy once; later calls use the GPU data.
    out = pred.predict(data.clone().to("cpu"))
    assert "omol_forces" in out or "forces" in out, list(out)
    model = pred.model.module
    print(f"model={args.model} system={args.system} natoms={natoms} "
          f"tf32={settings.tf32} compile={settings.compile} "
          f"mode={settings.execution_mode} "
          f"ac_chunk={model.backbone.blocks[0].edge_wise.activation_checkpoint_chunk_size} "
          f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(args.iters):
        step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / args.iters
    print(f"wall: {dt*1e3:.1f} ms/eval  {natoms/dt/1e3:.1f} katom/s  "
          f"peak mem {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")

    if args.compile:
        compiled_breakdown(step, dt)
        return

    instrument(model)
    for _ in range(2):
        step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 with_flops=True, record_shapes=True) as prof:
        step()
        torch.cuda.synchronize()
    gemm_report(prof)
    att = attribute(prof)
    per_kernel = att.pop("__per_kernel__")
    kern = att.pop(("__all_kernels__", ""), 0.0)
    total = sum(att.values())
    print(f"\nGPU kernel time {kern/1e3:.1f} ms (= {100*kern/1e3/(dt*1e3):.0f}% "
          f"of wall), attributed to CPU ops: {100*total/max(kern,1):.0f}%")
    print(f"{'region':<46s} {'fwd ms':>8s} {'bwd ms':>8s} {'total':>8s} {'%':>6s}")
    names = REGIONS + sorted({r for r, _ in att} - set(REGIONS))
    for r in sorted(names, key=lambda r: -(att.get((r, "fwd"), 0)
                                           + att.get((r, "bwd"), 0))):
        f, b = att.get((r, "fwd"), 0.0), att.get((r, "bwd"), 0.0)
        if f + b == 0:
            continue
        print(f"{r:<46s} {f/1e3:8.2f} {b/1e3:8.2f} {(f+b)/1e3:8.2f} "
              f"{100*(f+b)/total:5.1f}%")
    fw = sum(v for (r, p), v in att.items() if p == "fwd")
    print(f"{'-- forward / backward':<46s} {fw/1e3:8.2f} {(total-fw)/1e3:8.2f}")

    if args.top_kernels:
        top = sorted({r for r, _ in att}, key=lambda r: -(att.get((r, "fwd"), 0)
                                                        + att.get((r, "bwd"), 0)))
        for r in top[: args.top_kernels]:
            print(f"\n[{r}] top kernels")
            ks = sorted(((v, ph, k) for (rr, ph, k), v in per_kernel.items()
                         if rr == r), reverse=True)[:6]
            for v, ph, k in ks:
                print(f"   {ph} {v/1e3:7.2f} ms  {k[:110]}")


if __name__ == "__main__":
    main()
