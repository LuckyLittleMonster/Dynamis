"""Operand precision vs fp64 for the UMA-s edge block, on captured real data.

Emulates MMA operand rounding (TF32 via hardware TF32 matmul; FP16/BF16 by
rounding operands then exact fp32 GEMM) with fp32 accumulation, and reports the
relative error of the block output against the fp64 reference, plus operand
ranges (FP16 overflow/subnormal headroom).

Usage:
    python benchmarks/uma_fused/precision_check.py $SCRATCH   # dir holding uma_capture/
"""
import torch, sys
import dynamis_model.nnp.uma_fused.reference as R
SP = sys.argv[1]
dev = "cuda"
g = torch.load(f"{SP}/uma_capture/graph.pt")
ei = g["edge_index"].to(dev); D = g["wigner"].to(dev); Dinv = g["wigner_inv_env"].to(dev)
src, tgt = ei

def mm_factory(mode):
    def mm(a, b):  # a @ b with operand rounding emulation, fp32 accumulate
        if mode == "tf32":
            torch.backends.cuda.matmul.allow_tf32 = True
            return a.float() @ b.float()
        torch.backends.cuda.matmul.allow_tf32 = False
        if mode == "fp32":
            return a.float() @ b.float()
        dt = {"fp16": torch.float16, "bf16": torch.bfloat16}[mode]
        return a.to(dt).float() @ b.to(dt).float()
    return mm

def block(x, rad, w, mm, dt=torch.float32):
    a0, a1, a2 = R.rotate_pack(x.to(dt), src, tgt, D.to(dt), rad.to(dt))
    E, H = a0.shape[0], w.H
    h0 = mm(a0, w.W0.T.to(dt)) + w.b0.to(dt)
    gate, s0 = h0[:, :2*H], h0[:, 2*H:]
    h1 = mm(a1, w.W1.T.to(dt)); h2 = mm(a2, w.W2.T.to(dt))
    z = torch.cat((s0.view(E,3,H), h1.view(E,4,H), h2.view(E,2,H)), 1)
    gg = torch.sigmoid(gate).view(E,2,H)[:, list(R.GATE_IDX)]
    z = torch.cat((torch.nn.functional.silu(z[:, :1]), z[:, 1:]*gg), 1)
    g0 = mm(z[:,0:3].reshape(E,-1), w.V0.T.to(dt)) + w.c0.to(dt)
    g1 = mm(z[:,3:7].reshape(E,-1), w.V1.T.to(dt)); g2 = mm(z[:,7:9].reshape(E,-1), w.V2.T.to(dt))
    out = R.unpack_rotate_scatter(g0, g1, g2, Dinv.to(dt), tgt, x.shape[0])
    stats = {n: t for n, t in (("A", torch.cat((a0.flatten(), a1.flatten(), a2.flatten()))), ("z", z.flatten()))}
    return out, stats

for i in range(4):
    L = torch.load(f"{SP}/uma_capture/layer{i}.pt")
    x = L["x"].to(dev); rad = L["radial"].to(dev)
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
    ref, st = block(x, rad, w.to(torch.float64), lambda a, b: a @ b, torch.float64)
    line = f"layer {i}:"
    for n, t in st.items():
        a = t.abs()
        line += f" |{n}| max {a.max().item():.2e}, <6e-5 (fp16 subnormal) {((a>0)&(a<6.1e-5)).float().mean().item()*100:.1f}% ;"
    wmax = max(v.abs().max().item() for v in L["weights"].values())
    print(line, f"|W| max {wmax:.2e}")
    for mode in ("fp32", "tf32", "fp16", "bf16"):
        out, _ = block(x, rad, w, mm_factory(mode))
        rel = ((out.double()-ref).norm()/ref.norm()).item()
        print(f"    {mode:5s} operands, fp32 accum: rel err vs fp64 = {rel:.2e}")
    del L, x, rad
