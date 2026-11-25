"""Can the per-layer halo exchange live inside a CUDA graph? (NOTES_INTEG_B.md, design item "whole-predict graph")

    torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_capture_test.py [--system ch4_2k_splited]

1. GPUDirectExchanger (CUDA-IPC push + cuStreamWriteValue32/WaitValue32 generation counter): capture one forward
   push in a CUDA graph on every rank, replay it with new inputs while the LAST rank is delayed inside the graph
   (torch.cuda._sleep before its push) and compare the ghost rows against an eager push of the same input.
   The generation number is a host-side counter frozen into the captured mem-op nodes -> from the 2nd replay on,
   the wait is already satisfied and the reader can see stale ghost rows.
2. SymmMemExchanger (prototype, pure torch ops): x buffers in torch symmetric memory, push = index_select +
   index_copy_ into the peer's buffer view, sync = symm-mem barrier (device-side signal pads). Same test.
"""
import argparse
import os

import numpy as np
import torch
import torch.distributed as dist


class SymmMemExchanger:
    """capturable halo push: same layout as GPUDirectExchanger ([local | ghosts by source rank]).
    Forward only + backward (ghost grads -> owners, index_add) for the design; fixed buffers -> fixed addresses."""

    def __init__(self, pinfo, feature_dim, device, cap_rows=None):
        import torch.distributed._symmetric_memory as symm_mem
        self.rank, self.W = dist.get_rank(), dist.get_world_size()
        self.F = feature_dim
        n_local = len(pinfo.partition_indices) if not hasattr(pinfo, "num_local") else pinfo.num_local
        so = pinfo.send_offsets.to(device=device, dtype=torch.int64)
        ro = pinfo.recv_offsets.to(device=device, dtype=torch.int64)
        n_local = int(n_local)
        all_ro = [torch.zeros_like(ro) for _ in range(self.W)]
        dist.all_gather(all_ro, ro)
        nl = torch.tensor([n_local], device=device, dtype=torch.int64)
        all_nl = [torch.zeros_like(nl) for _ in range(self.W)]
        dist.all_gather(all_nl, nl)
        self.n_local = n_local
        self.n_full = n_local + int(ro[-1])
        rows = [int(all_nl[r]) + int(all_ro[r][-1]) for r in range(self.W)]
        self.cap = cap_rows or max(rows)
        self.buf = symm_mem.empty(self.cap, feature_dim, dtype=torch.float32, device=device)
        self.hdl = symm_mem.rendezvous(self.buf, dist.group.WORLD)
        sli = pinfo.send_local_indices.to(device=device, dtype=torch.int64)
        so_h, self.peers = so.tolist(), []
        for r in range(self.W):
            if r == self.rank or so_h[r + 1] == so_h[r]:
                continue
            src = sli[so_h[r]:so_h[r + 1]]
            start = int(all_nl[r]) + int(all_ro[r][self.rank])
            dst = torch.arange(start, start + src.numel(), device=device)
            self.peers.append((r, src, dst, self.hdl.get_buffer(r, [self.cap, feature_dim], torch.float32)))

    def forward(self, x_local):
        self.buf[:self.n_local].copy_(x_local)
        for r, src, dst, peer in self.peers:
            peer.index_copy_(0, dst, x_local.index_select(0, src))
        self.hdl.barrier(channel=0)
        return self.buf[:self.n_full].clone()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_2k_splited")
    ap.add_argument("--replays", type=int, default=6)
    ap.add_argument("--sleep", type=int, default=200_000_000, help="cycles the last rank sleeps inside the graph")
    ap.add_argument("--skip-gpudirect", action="store_true")
    args = ap.parse_args()
    from dynamis import Simulator, SimulatorConfig
    from dynamis_state import TorchDistEnv
    from dynamis_integrator import Verlet
    from dynamis_model.nnp import UMAModel
    from dynamis_model.comm.exchanger import GPUDirectExchanger
    import importlib.util
    spec = importlib.util.spec_from_file_location("db", os.path.join(os.path.dirname(__file__), "dist_bench.py"))
    db = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(db)

    data_dir = os.environ.get("DYNAMIS_DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../experiments/exp_datasets/baselines"))
    xyz = os.path.join(data_dir, args.system + ".xyz")
    tde = TorchDistEnv(is_distributed=True)
    de = tde.dist_env
    rank, W = de.global_rank, de.world_size
    dev = tde.device
    model = UMAModel("uma-s-1p2", dataset="omol", device=dev.type)
    out_dir = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"dist_cap_{os.getpid()}")
    os.makedirs(out_dir, exist_ok=True)
    cfg = SimulatorConfig(initial_temperature_K=298.0, timestep_fs=0.5, total_steps=1, side_length_angstrom=db.lattice_side(xyz), cutoff_angstrom=6.0,
                          partition_algorithm="sfc_morton", rebalance_interval=0, traj_interval=0,
                          enable_drift_watchdog=False, output_dir=out_dir)
    sim = Simulator(model, Verlet(dt=0.5), de, cfg, dev)
    sim.setup(xyz)
    pinfo = sim.state.local_partition_info
    n_local = sim.state.local_state.num_atoms
    F = 1152   # one layer's feature width (9 * 128)
    gen = torch.Generator(device=dev).manual_seed(rank)
    base = torch.randn(n_local, F, device=dev, generator=gen)
    last = rank == W - 1

    def run(name, push):
        static_in = base.clone()
        ref0 = push(static_in).clone()     # eager warm-up (also sets up IPC lazily)
        torch.cuda.synchronize()
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.cuda.graph(g):
                if last:
                    torch.cuda._sleep(args.sleep)
                out = push(static_in)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        dist.barrier()
        bad = []
        for k in range(args.replays):
            static_in.copy_(base + (k + 1))
            torch.cuda.synchronize()
            dist.barrier()
            g.replay()
            got = out.clone()
            torch.cuda.synchronize()
            dist.barrier()
            ref = push(base + (k + 1)).clone()   # eager, correct sync
            torch.cuda.synchronize()
            dist.barrier()
            ghost_err = (got[n_local:] - ref[n_local:]).abs().max().item() if got.shape[0] > n_local else 0.0
            bad.append(ghost_err)
        errs = [None] * W
        dist.all_gather_object(errs, bad)
        if rank == 0:
            for r in range(W):
                print(f"{name}: rank {r} max |ghost(replay) - ghost(eager)| per replay: "
                      + " ".join(f"{e:.3g}" for e in errs[r]))

    if not args.skip_gpudirect:
        ex = GPUDirectExchanger()
        ex.setup_exchanger(F, pinfo, dev)
        try:
            run("GPUDirect (IPC + stream mem-op generation counter)", lambda x: ex.feature_push_impl(x, pinfo))
        except Exception as e:  # noqa
            print(f"[rank {rank}] GPUDirect capture failed: {type(e).__name__}: {e}")
    try:
        sx = SymmMemExchanger(pinfo, F, dev)
        run("SymmMem (symmetric memory + device barrier)", sx.forward)
    except Exception as e:  # noqa
        import traceback
        traceback.print_exc()
        print(f"[rank {rank}] SymmMem failed: {type(e).__name__}: {e}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
