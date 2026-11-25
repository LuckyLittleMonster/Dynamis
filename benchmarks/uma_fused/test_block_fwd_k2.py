"""Direction B prototype: K2 (cute_block_fwd_k2.py) computes node messages from saved zp / g.
The saved zp / g come from cute_block_fwd_v3 --save here (stand-in for K0 + K1).

    R_ILV=1 TILE_LOCAL=1 python benchmarks/uma_fused/test_block_fwd_k2.py --capture $UMA_CAP2K [--layer 1] [--no-ref]
"""
import argparse, os, sys, time
import torch
import cutlass.cute as cute
sys.path.insert(0, os.path.dirname(__file__))
from test_block_fwd_v3 import prepare, ORDER, cu  # noqa: E402
from dynamis_model.nnp.uma_fused.cute_block_fwd_v3 import block_fwd_host as v3_host  # noqa: E402
import importlib
k2_host = importlib.import_module('dynamis_model.nnp.uma_fused.' + os.environ.get('K2_MOD', 'cute_block_fwd_k2')).block_fwd_host
if 0: from dynamis_model.nnp.uma_fused.cute_block_fwd_k2 import block_fwd_host as k2_host  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--capture", required=True)
ap.add_argument("--layer", type=int, default=1)
ap.add_argument("--no-ref", action="store_true")
args = ap.parse_args()
inp, ref64, out_fc, E, Ep = prepare(args.capture, args.layer, no_ref=args.no_ref, save=True)
nsm = torch.cuda.get_device_properties(0).multi_processor_count
a = tuple(cu(inp[k]) for k in ORDER) + (nsm,)
f3 = cute.compile(v3_host, *a, 0, True)
f3(*a); torch.cuda.synchronize()
out3 = inp["node_out"].clone()
inp["node_out"].zero_()
t0 = time.time()
f2 = cute.compile(k2_host, *a, 0, False)
print(f"E={E} tiles={Ep // 128}; K2 compile {time.time() - t0:.1f}s")
f2(*a); torch.cuda.synchronize()
out = inp["node_out"]
rel = lambda p, q: ((p.double() - q.double()).norm() / q.double().norm()).item()
print(f"K2 vs fused v3: {rel(out, out3):.2e}" + (f"   K2 vs fp64: {rel(out, ref64):.2e}   v3 vs fp64: {rel(out3, ref64):.2e}" if ref64 is not None else ""))
o1 = out.clone(); f2(*a); torch.cuda.synchronize()
print(f"bitwise reproducible: {torch.equal(o1, out)}")
def tm(fn):
    for _ in range(3): fn(*a)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(20): fn(*a)
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / 20
print(f"K2: {tm(f2):.3f} ms   (v3 fwd+save: {tm(f3):.3f} ms)")
