# modisp

modisp computes multimode Rayleigh and Love dispersion in 1-D layered media.
It supports single models and large batches through the same Python API, with
an FP64 CPU backend and an optional CUDA 12 backend.

## Install

Build the 0.6.0.dev3 CPU package with Python 3.10 or newer,
CMake 3.22 or newer, and a C++17 compiler.

```sh
git clone --branch dev/0.6.0-dev3 https://github.com/YuanYusung/modisp.git
cd modisp
python -m pip install .
modisp doctor
```

For NVIDIA GPUs on Linux, build the matching `modisp-cuda12` plugin.
See the [installation guide](docs/INSTALL.md).

## Quick start

```python
import numpy as np
from modisp import dispersion

model = np.array([[0.3, 2.0, 0.8, 2.0],
                  [0.0, 5.0, 2.8, 2.6]])
periods = np.geomspace(0.1, 10.0, 30)
result = dispersion(model, periods, nmodes=2, wave="rayleigh",
                    backend="auto", group_velocity=True)
print(result.phase_velocity[0, 0], result.group_velocity[0, 0])
```

Model columns are thickness, P velocity, S velocity and density in km, km/s
and g/cm³. A zero-thickness last row represents the half-space. Use
`dispersion_batch` for many models or reuse a `Solver` across calls. Results
include validity masks and numerical diagnostics.

## What’s new in 0.6.0.dev3

- Adaptive CPU and CUDA solves choose between independent frequency search
  and two-anchor continuation. Results record the route and its reason.
- Optional FP64 phase-velocity kernels, displacement and traction
  eigenfunctions, mode orders and branch tracking on CPU and CUDA.
- Selected CUDA FP32 Rayleigh traces use FP64 checks for isolated
  fundamental roots.

Phase velocity uses FP64 by default. Adaptive CUDA supports opt-in FP32.

[API](docs/API.md) ·
[中文快速开始](docs/QUICKSTART_ZH.md) · [Changelog](CHANGELOG.md)
