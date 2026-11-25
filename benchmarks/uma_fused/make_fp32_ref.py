"""fp16 agent: fairchem uma-s-1p2 eager FP32 (no TF32) energy + forces on the e2e harness graph -> .pt"""
import sys
import torch
sys.argv += []
import e2e_forces as E  # noqa: E402
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
system, out = sys.argv[1], sys.argv[2]
pred, data = E.load(system, False, tf32=False)
o = pred.predict(data.clone())
o2 = pred.predict(data.clone())
print(system, "E", o["energy"].item(), "run-to-run forces rel",
      ((o2["forces"] - o["forces"]).norm() / o["forces"].norm()).item())
torch.save({"energy": o["energy"].detach().cpu(), "forces": o["forces"].detach().cpu()}, out)
