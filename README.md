# Coupled Bubble Control

High-performance simulation and reinforcement-learning control of
acoustically coupled bubbles with one-dimensional translational motion.

This repository contains the research code developed for studying
the position control of interacting acoustic bubbles using a coupled
Keller–Miksis model and Proximal Policy Optimization (PPO).

> **Project status**
>
> This repository is maintained as a research-code snapshot supporting
> the associated publication and numerical experiments.
>
> The Numba/CUDA backend was used for the main simulation and
> reinforcement-learning experiments.
>
> The Numba/CPU backend provides an independently implemented,
> optimized CPU reference and supports CPU-based simulation and training.
>
> The CuPy RawKernel backend remains experimental and has not been
> fully verified.


## Overview

The project combines:

- Nonlinear radial and translational bubble dynamics.
- Acoustic bubble–bubble interactions.
- Implicit acceleration coupling between interacting bubbles.
- Adaptive time integration of coupled ordinary differential equations.
- Parallel simulation of independent bubble systems.
- Reinforcement-learning-based position control.

The simulation framework supports both GPU and CPU execution through
a common vectorized environment interface.


## Main features

### Numerical simulation

- Coupled Keller–Miksis bubble dynamics.
- One-dimensional translational motion.
- Multiple interacting bubbles per simulated system.
- Adaptive explicit Runge–Kutta–Cash–Karp 4(5) integration.
- Independent adaptive time stepping for each system.
- Terminal collision-event detection.
- Optional dense trajectory output.
- Multiple algorithms for solving the acceleration coupling equations.

### High-performance computing

- GPU execution using Numba/CUDA.
- Shared-memory-based and warp-specialized GPU implementations.
- Multithreaded CPU execution using Numba.
- Batched CPU integration.
- SIMD-friendly data layout and loop-based computations.
- Fused CPU kernels with reduced temporary memory allocation.
- Configurable CPU batch sizes and thread counts.

### Reinforcement learning

- Proximal Policy Optimization (PPO).
- Vectorized simulation environments.
- CPU- and CUDA-based training configurations.
- Configurable physical parameters, reward functions and control tasks.
- TensorBoard logging.
- Model evaluation and trajectory sampling.
- Interactive trajectory visualization.


## Computational backends

| Backend | Implementation | Status |
| --- | --- | --- |
| `numba` | Numba/CUDA | Verified; primary GPU implementation |
| `numba_cpu` | Numba/CPU | Verified on selected reference cases |
| `cupy_cuda` | CuPy RawKernel | Experimental |

### GPU backend

The Numba/CUDA backend is designed for the simultaneous integration
of large ensembles of independent coupled bubble systems.

Two GPU kernel variants are available:

| Variant | Description |
| --- | --- |
| `shared` | Shared-memory-based implementation |
| `warp` | Warp-specialized implementation |

The GPU implementation uses a matrix-free iterative method to solve
the acceleration coupling equations, avoiding the explicit assembly
and storage of dense coupling matrices.

### CPU backend

The Numba/CPU backend provides an alternative computational
implementation and a reference for CPU–GPU performance comparisons.

Independent systems are grouped into batches, allowing a combination
of SIMD-friendly computations within batches and multithreaded
execution across batches.

Two integrator variants are available:

| Variant | Description |
| --- | --- |
| `batched` | Array-oriented batched implementation |
| `batched_fused` | Optimized implementation using explicit loops, kernel fusion and reduced temporary allocation |

The fused implementation includes optimizations of:

- Runge–Kutta stage computations.
- Acoustic field evaluation.
- Local right-hand-side evaluation.
- Scratchpad utilization and temporary array allocation.

The CPU backend also supports three linear solver implementations:

| Linear solver | Description |
| --- | --- |
| `dense_lapack` | Dense direct solution using `numpy.linalg.solve` |
| `dense_gauss` | In-place Gaussian elimination with partial pivoting |
| `matrix_free` | Matrix-free fixed-point iteration |

The direct solvers provide numerical references for the iterative
coupling algorithm.

For the small coupled systems considered in this work, the custom
Gaussian elimination implementation also provides a competitive
alternative to general-purpose dense linear algebra routines.


## Performance

The repository includes performance benchmarks for both CPU and GPU
implementations.

The benchmark framework allows investigation of:

- Simulation throughput.
- Scaling with the number of independent systems.
- Scaling with the number of interacting bubbles.
- CPU thread-count scaling.
- CPU batch-size selection.
- GPU kernel configuration.
- Linear solver performance.
- CPU kernel fusion and memory allocation optimizations.

### CPU optimization

*Figure placeholder: Performance comparison of the original and
optimized CPU implementations.*

<!--
![CPU optimization results](docs/figures/cpu_optimization.png)
-->

### CPU batch-size and thread-count scaling

*Figure placeholder: CPU simulation throughput as a function of
batch size and thread count.*

<!--
![CPU scaling](docs/figures/cpu_batch_scaling.png)
-->

### CPU and GPU performance comparison

*Figure placeholder: CPU and GPU simulation throughput for systems
containing two, three and four interacting bubbles.*

<!--
![CPU and GPU performance](docs/figures/cpu_gpu_performance.png)
-->

### Performance analysis tools

The repository also includes dedicated CPU microbenchmarks and
profiling utilities for investigating:

- Small dense linear systems.
- Runge–Kutta stage computations.
- Numba Runtime (NRT) memory allocations.
- Execution times of individual integration phases.
- LLVM intermediate representation and generated assembly.
- Compiler-generated SIMD instructions.

These utilities were used during the development and optimization
of the CPU reference implementation.


## Dependencies

The simulation framework is implemented in Python.

Main numerical dependencies:

- NumPy
- SciPy
- Numba
- Matplotlib
- Tyro

Additional dependencies for reinforcement learning:

- PyTorch
- PyYAML
- TensorBoard
- Zarr

Optional dependencies:

- CuPy, for the experimental RawKernel backend.
- Streamlit and Plotly, for the trajectory viewer.
- threadpoolctl, for linear algebra microbenchmarks.

GPU execution requires a CUDA-capable NVIDIA GPU and a compatible
CUDA software environment.

The CPU backend does not require a CUDA-capable GPU.

The optional CPU phase profiler currently uses the Windows
high-resolution performance counter.


## Numerical verification

The numerical implementations can be compared using the
verification scripts provided in the repository.

The verification framework includes:

- Pointwise numerical simulations.
- Parametric studies.
- Comparisons between CPU and GPU implementations.
- Comparisons between direct and iterative coupling solvers.
- Comparisons between the original and fused CPU implementations.
- Collision-event verification.

The cross-backend verification script evaluates solver termination
statuses, trajectory errors and terminal event times.

Selected verification cases include two- and four-bubble systems,
as well as a collision-terminated trajectory.

Run commands from the repository root directory.

### CPU–GPU verification

```bash
python scripts/verify_CKM1D_backends.py \
    --scene-id all \
    --methods gpu cpu_fused_gauss cpu_fused_matrix_free \
    --no-save-results
```

### CPU-only verification

```bash
python scripts/verify_CKM1D_backends.py \
    --scene-id all \
    --methods cpu_gauss cpu_fused_gauss cpu_matrix_free cpu_fused_matrix_free \
    --no-save-results
```

The reference implementation and additional numerical comparisons
are available in:

- `coupledbubble_control/reference/`
- `notebooks/model_verification.ipynb`


## Running performance benchmarks

### GPU benchmark

```bash
python scripts/benchmarks/kernel_prof.py \
    --scene-id 2B_TYPICAL \
    --backend numba \
    --variant warp \
    --num-systems 1024 \
    --systems-per-block 32 \
    --kernel-steps 4096 \
    --measured-steps 3
```

### CPU benchmark

```bash
python scripts/benchmarks/cpu_batch_prof.py \
    --scene-id 2B_TYPICAL \
    --num-systems 1024 \
    --variant batched_fused \
    --lin-solver dense_gauss \
    --batch-sizes 32 64 128 \
    --thread-counts 1 4 8 \
    --no-include-full-batch \
    --warm-up-steps 1 \
    --measured-steps 3
```

The benchmark performs an initial warm-up to exclude JIT compilation
from the reported steady-state execution times.

Larger benchmark sweeps can be configured using:

- `scripts/benchmarks/prof_cpu_batch.sh`
- `scripts/benchmarks/prof_simu_time.sh`

Dedicated CPU microbenchmarks are available in the same directory.


## Reinforcement learning

The reinforcement-learning implementation uses PPO to train
controllers for coupled bubble systems.

Training configurations are provided for systems containing:

- Two interacting bubbles.
- Three interacting bubbles.
- Four interacting bubbles.

The simulation backend, computational device and relevant solver
parameters can be selected through configuration files and
command-line arguments.

### GPU training

```bash
python scripts/train_pos_control/train_ppo.py \
    --config 2B_distance_control_ppo.yaml \
    --runmode train \
    --backend numba
```

### CPU training

```bash
python scripts/train_pos_control/train_ppo.py \
    --config 2B_distance_control_ppo.yaml \
    --runmode train \
    --backend numba_cpu \
    --torch-num-threads 1
```

The provided CPU configurations use the fused CPU implementation
with Gaussian elimination.

CPU batch sizes and Numba thread counts can be adjusted independently
of the PyTorch thread count.

The configuration files are located in:

```text
scripts/train_pos_control/configs/
```

### Training results

The following figure illustrates a historical training run for a
two-bubble position-control task using 8192 parallel environments.

![Example PPO training curve](docs/figures/b2_episode_reward_and_length_crop.png)

### Training monitoring

Training progress can be monitored using TensorBoard:

```bash
tensorboard --logdir scripts/train_pos_control/runs --port 6006
```

To access TensorBoard from another machine on a trusted local network:

```bash
tensorboard --logdir scripts/train_pos_control/runs --port 6006 --bind_all
```

### RL implementation note

The current training implementation retains the legacy PPO/GAE
formulation used in the original experiments.

An off-by-one issue in terminal-mask indexing and the treatment of
simultaneous termination and timeout have been identified for
subsequent correction and evaluation.

Historical training results should be interpreted in this context.


## Example trajectories

Trained controllers can be evaluated and used to generate
controlled bubble trajectories.

*Figure placeholder: Example controlled trajectories of interacting
bubbles.*

<!--
![Controlled bubble trajectories](docs/figures/trajectory_example.png)
-->

Trajectory analysis notebooks are available in `notebooks/`.

An interactive trajectory viewer is also provided:

```bash
streamlit run trajectory_viewer/trajectory_viewer_app.py
```


## Repository structure

```text
coupled-bubble-control/
├── coupledbubble_control/
│   ├── backends/
│   │   ├── common/
│   │   ├── numba/              # Numba/CUDA backend
│   │   ├── numba_cpu/          # Numba/CPU backend
│   │   │   ├── linalg/         # Linear solvers
│   │   │   └── system_definitions/
│   │   └── cupy_cuda/          # Experimental GPU backend
│   ├── envs/                   # Vectorized RL environments
│   ├── models/                 # Physical models
│   ├── reference/              # Reference implementation
│   └── rl/                     # Reinforcement learning
├── scripts/
│   ├── benchmarks/             # Benchmarks and profiling tools
│   ├── train_pos_control/      # Training scripts and configurations
│   └── verify_CKM1D_*.py       # Numerical verification scripts
├── notebooks/                  # Numerical analysis and visualization
├── trajectory_viewer/          # Interactive trajectory viewer
├── docs/
│   └── figures/
└── README.md
```


## Notes

This repository is intended for scientific research and
reproducibility rather than general-purpose production use.

The CPU and GPU implementations have been compared on selected
numerical verification cases. These comparisons do not constitute
exhaustive validation for arbitrary physical parameters or system
sizes.

Performance depends on the computational hardware, physical
parameters, system size, integration tolerances and solver
configuration.