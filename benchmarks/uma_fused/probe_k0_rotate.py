"""Direction C3 / B+C3 estimate: time a standalone 'K0' pre-kernel that writes the conv1 A operands
A[e, M, 0:256] = (D[e] x[src|tgt])[L(M)] * radial[e, RAD_ROW[M]]  (FP16, M-row order, [Ep, 2304])
so that the main kernel could TMA-load A instead of running gather/rotation producers.
Also writes y = D x (unscaled) if --y (what a backward would want instead of A).

    python benchmarks/uma_fused/probe_k0_rotate.py --capture $UMA_CAP16K
"""
import argparse, os, sys
import torch, triton, triton.language as tl
sys.path.insert(0, os.path.dirname(__file__))
import dynamis_model.nnp.uma_fused.reference as R

M_PERM, RAD_ROW = R.M_PERM, R.RAD_ROW
LBLK = {0: (0,), 1: (1, 2, 3), 2: (4, 5, 6, 7, 8)}
def lof(L):
    return 0 if L == 0 else (1 if L < 4 else 2)

def gen_src():
    lines = []
    for side in range(2):
        node = "ns" if side == 0 else "nt"
        for j in range(9):
            lines.append(f"    x{j} = tl.load(x_ptr + {node}[:, None] * 1152 + {j} * 128 + ch[None, :]).to(tl.float32)")
        for m in range(9):
            L = M_PERM[m]
            terms = " + ".join(f"tl.load(d_ptr + e[:, None] * 81 + {L * 9 + j}) * x{j}" for j in LBLK[lof(L)])
            lines.append(f"    y = {terms}")
            lines.append(f"    if SCALE:\n        y = y * tl.load(r_ptr + e[:, None] * 1536 + {RAD_ROW[m] * 256 + side * 128} + ch[None, :]).to(tl.float32)")
            lines.append(f"    tl.store(a_ptr + e[:, None] * 2304 + {m * 256 + side * 128} + ch[None, :], y.to(tl.float16))")
    body = "\n".join(lines)
    return f'''
@triton.jit
def k0(x_ptr, src_ptr, tgt_ptr, d_ptr, r_ptr, a_ptr, BE: tl.constexpr, SCALE: tl.constexpr):
    pid = tl.program_id(0)
    e = pid * BE + tl.arange(0, BE)
    ch = tl.arange(0, 128)
    ns = tl.load(src_ptr + e)
    nt = tl.load(tgt_ptr + e)
{body}
'''

src = gen_src()
path = os.path.join(os.path.dirname(__file__), "_k0_gen.py")
open(path, "w").write("import triton\nimport triton.language as tl\n" + src)
sys.path.insert(0, os.path.dirname(path))
from _k0_gen import k0  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--capture", required=True)
ap.add_argument("--layer", type=int, default=1)
args = ap.parse_args()
g = torch.load(os.path.join(args.capture, "graph.pt"))
L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
dev = "cuda"
ei = g["edge_index"].to(dev)
E = ei.shape[1]
Ep = (E + 127) // 128 * 128
def padrows(t):
    o = torch.zeros((Ep,) + t.shape[1:], dtype=t.dtype, device=dev); o[:E] = t; return o.contiguous()
x = L["x"].to(dev).half().contiguous()
src = padrows(ei[0].int()); tgt = padrows(ei[1].int())
D = padrows(g["wigner"].to(dev).reshape(-1, 81).float())
rad = padrows(L["radial"].to(dev).half())
A = torch.empty(Ep, 2304, dtype=torch.float16, device=dev)
for BE in (8, 16, 32):
 for nw in (2, 4, 8):
   for scale in (1, 0):
     fn = lambda: k0[(Ep // BE,)](x, src, tgt, D, rad, A, BE=BE, SCALE=scale, num_warps=nw)
     fn(); torch.cuda.synchronize()
     if scale and BE == 32:
         a0, a1, a2 = R.rotate_pack(x.float()[:, :, :].float(), ei[0][:4096], ei[1][:4096], D[:4096].view(-1, 9, 9), rad[:4096].float())
         ref = torch.cat((a0.view(-1, 3, 256), a1.view(-1, 4, 256), a2.view(-1, 2, 256)), 1).reshape(4096, -1)
         print("rel err vs fp32 rotate_pack (first 4096 edges):", ((A[:4096].float() - ref).norm() / ref.norm()).item())
     for _ in range(3): fn()
     s, e_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
     s.record()
     for _ in range(20): fn()
     e_.record(); torch.cuda.synchronize()
     ms = s.elapsed_time(e_) / 20
     gb = Ep * (2304 * 2 + 81 * 4 + (1536 * 2 if scale else 0)) / 1e9
     print(f"K0 BE={BE} nw={nw} scale={scale}: {ms:.3f} ms  ({gb:.2f} GB DRAM min -> {gb / ms:.2f} TB/s)  E={E}")
