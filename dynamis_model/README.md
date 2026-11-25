# dynamis_model

`dynamis_model` wraps neural network potentials (NNPs) with the distributed primitives needed to evaluate them across multiple GPUs using the state described by `dynamis_state`.

---

## Design

Evaluating an NNP in a distributed setting requires three steps per timestep:

```
1. Gather boundary atoms
   Each GPU uses the halo map in DynamisState to fetch the positions of
   atoms that belong to neighbouring partitions but fall within the cutoff
   radius of its own atoms. After this step every GPU has a complete local
   neighbourhood graph.

   Note: for GNN-based NNPs, boundary vertices must be fetched once per
   message-passing layer, not just once per timestep. After each layer,
   updated atom embeddings on one partition may be needed by a neighbouring
   partition as inputs to the next layer. The number of halo exchanges per
   timestep therefore scales with the number of GNN layers.

2. Compute energy locally
   The NNP is evaluated on the local graph. Each GPU produces a scalar
   local energy contribution. No inter-GPU communication is required at
   this stage.

3. Compute forces via autograd
   Positions are tracked with requires_grad=True. Calling energy.backward()
   lets PyTorch propagate gradients back through the model, yielding forces
   as F = -dE/dx without any hand-written force expressions.
```

The `DynamisModel` abstract base class (`src/dynamis_model/potential.py`) formalises this contract. Every concrete model must implement `__call__`, which receives a `DynamisState` and returns `(energy, forces)`:

```python
class DynamisModel(ABC):
    @abstractmethod
    def __call__(
        self, distributed_state: DynamisState, *args, **kwargs
    ) -> Tuple[Union[float, torch.Tensor], torch.Tensor]:
        ...
```

The C++ extension (`dynamis_model_impl`) will house the low-level distributed communication primitives for step 1. The energy evaluation (step 2) and autograd (step 3) are pure Python / PyTorch.

---

## Installation

### Prerequisites

- Python >= 3.8
- PyTorch >= 2.0.0
- `dynamis_state` installed (see `../dynamis_state/README.md`)
- CMake >= 3.25 and a CUDA 12.x toolkit (for the C++ extension)
- `scikit-build-core >= 0.5` (installed automatically by pip)

### CUDA location

Set `CUDA_HOME` (HPC/SLURM) or `CUDAToolkit_ROOT` if CUDA is not found automatically:

```bash
export CUDA_HOME=/path/to/cuda
```

### Development (editable) install

From the `dynamis_model/` directory:

```bash
pip install -e .
```

CMake build artefacts go to `skbuild/`. Re-run `pip install -e .` after any C++ change.

### Wheel build

```bash
pip install build
python -m build --wheel
```

---

## Package layout

| Path | Role |
|---|---|
| `src/dynamis_model/potential.py` | `DynamisModel` abstract base class |
| `src/dynamis_model_bindings.cpp` | pybind11 bindings for C++ distributed primitives |
| `src/dynamis_model/__init__.py` | Python re-exports |

---

## Compile cache and reproducibility (UMA)

`UMAModel` (compiled fairchem settings and the fused path) uses a **persistent** inductor cache so that fresh
processes reuse the same autotuned Triton kernel configs and give bitwise-identical energies / forces
(`src/dynamis_model/compile_cache.py` has the details):

| env | default | meaning |
|---|---|---|
| `TORCHINDUCTOR_CACHE_DIR` | unset | if set (to anything but torch's `/tmp/torchinductor_<user>` default) it is used as is |
| `DYNAMIS_COMPILE_CACHE_DIR` | `$XDG_CACHE_HOME/dynamis/inductor` (`~/.cache/dynamis/inductor`) | cache directory otherwise |
| `DYNAMIS_COMPILE_CACHE` | `1` | `0`: leave torch's node-local `/tmp` default (bits then depend on which process autotuned first on that node) |
| `DYNAMIS_COMPILE_CACHE_SIZE_TAG` | `1` | key the compiled-graph cache entries by the node count (else a 2k run can load a graph compiled for 16k: different code, different bits) |
| `DYNAMIS_INDUCTOR_DETERMINISTIC` | `0` | `1`: `torch._inductor.config.deterministic` (no measurable cost, but NOT a substitute for the shared cache: cold processes still differed at 2k) |
| `DYNAMIS_UMA_HEAD_FP64` | `1` | per-atom energy MLP in FP64 (removes the TF32 energy bias of the head, ~-6.8e-5 eV/atom) |

The `*.best_config` files and the `fxgraph/` entries (which bundle their autotuned kernels) decide the bits; they are keyed by the
kernel source (incl. GPU compute capability / SM count) and the torch build, so one directory can be shared
(shared file system or copied) between machines with the same GPU model and torch/triton versions. An empty
directory works; the first compile is just slower.

---

## Implementing a New Model

Subclass `DynamisModel` and implement `__call__`. The implementation is responsible for:

1. Reading the partition and halo information from `distributed_state`
2. Building the local neighbourhood graph
3. Running the NNP forward pass with `positions.requires_grad_(True)`
4. Calling `energy.backward()` and reading `positions.grad` as forces

```python
import torch
from dynamis_model.potential import DynamisModel
from dynamis_state import DynamisState


class MyNNP(DynamisModel):
    def __init__(self, ...):
        # load model weights, set cutoff, etc.
        ...

    def __call__(self, distributed_state: DynamisState, **kwargs):
        positions = distributed_state.local_partition_info.atom_positions
        positions = positions.detach().requires_grad_(True)

        # --- step 1: gather halo atoms (distributed primitive, TBD) ---
        # full_positions = gather_halo(positions, distributed_state)

        # --- step 2: compute local energy ---
        energy = self._forward(positions, ...)

        # --- step 3: forces via autograd ---
        energy.backward()
        forces = -positions.grad

        return energy, forces

    def _forward(self, positions, ...):
        # NNP graph construction and message passing
        ...
```

The model does not need to concern itself with how atoms were partitioned — that is handled by `dynamis_state`. It only sees its own local atoms plus whatever halo atoms the distributed primitives deliver.
