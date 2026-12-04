# CUDA Multi-Process Service (MPS) Guide

When running multiple simulations on the same GPU, NVIDIA's default time-slicing between CUDA contexts introduces significant overhead. CUDA MPS (Multi-Process Service) enables true concurrent kernel execution from different processes, eliminating context-switch overhead.

## When to Use MPS

| Scenario | Without MPS | With MPS |
|----------|-------------|----------|
| Small grid (16^3), 2 processes | 2.1x slower per process | 1.06x slower per process |
| Medium grid (40^3), 2 processes | 2.1x slower per process | 1.6x slower per process |
| Separate GPUs | No benefit | No benefit (not needed) |

**Use MPS when:**
- Running multiple simulations on the **same GPU**
- The grid is small enough that a single simulation doesn't fully saturate the GPU

**Not needed when:**
- Each simulation runs on a separate GPU
- Only one simulation runs at a time

## Usage from Command Line

### Start MPS

```bash
# Set the target GPU and pipe directory
export CUDA_VISIBLE_DEVICES=2              # GPU to share
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-$USER
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log-$USER
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY

# Start the MPS daemon
nvidia-cuda-mps-control -d
```

### Run Programs

```bash
# Client processes leave CUDA_VISIBLE_DEVICES unset (see Important Notes)
# Only set the pipe directory so they connect to the MPS daemon
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-$USER
unset CUDA_VISIBLE_DEVICES

python simulation1.py &
python simulation2.py &
wait
```

### Stop MPS

```bash
echo quit | CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-$USER nvidia-cuda-mps-control
```

## Usage from Python

MPS can be managed entirely from within a Python script using `subprocess` and `multiprocessing`:

```python
import os
import subprocess
import time
import multiprocessing as mp


GPU_ID = "2"
MPS_PIPE = f"/tmp/nvidia-mps-{os.environ['USER']}"
MPS_LOG = f"/tmp/nvidia-mps-log-{os.environ['USER']}"


def start_mps(gpu_id):
    """Start MPS daemon on the specified GPU."""
    os.makedirs(MPS_PIPE, exist_ok=True)
    os.makedirs(MPS_LOG, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    env["CUDA_MPS_PIPE_DIRECTORY"] = MPS_PIPE
    env["CUDA_MPS_LOG_DIRECTORY"] = MPS_LOG
    subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, check=True)
    time.sleep(0.5)


def stop_mps():
    """Stop the MPS daemon."""
    env = os.environ.copy()
    env["CUDA_MPS_PIPE_DIRECTORY"] = MPS_PIPE
    subprocess.run(["nvidia-cuda-mps-control"], input=b"quit", env=env)
    time.sleep(0.5)


def worker(seed, q_out):
    """Worker function running in a child process."""
    # MPS client setup: remove CUDA_VISIBLE_DEVICES, set pipe directory
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    os.environ["CUDA_MPS_PIPE_DIRECTORY"] = MPS_PIPE

    import numpy as np
    from polymerfts.theory.propagator_solver import PropagatorSolver

    np.random.seed(seed)
    solver = PropagatorSolver(
        nx=[32]*3, lx=[4.0]*3, ds=1/40,
        bond_lengths={"A": 1.0, "B": 1.0},
        bc=["periodic"]*6,
        chain_model="continuous", numerical_method="rqm4", platform="cuda",
    )
    solver.add_polymer(1.0, [["A", 0.5, 0, 1], ["B", 0.5, 1, 2]])
    w = {"A": np.random.normal(0, 5.0, 32**3),
         "B": np.random.normal(0, 5.0, 32**3)}

    solver.compute_propagators(w)
    Q = solver.get_partition_function(0)
    q_out.put((seed, Q))


if __name__ == "__main__":
    # Must use "spawn" - CUDA does not support fork
    ctx = mp.get_context("spawn")

    start_mps(GPU_ID)
    try:
        q = ctx.Queue()
        p0 = ctx.Process(target=worker, args=(0, q))
        p1 = ctx.Process(target=worker, args=(1, q))
        p0.start(); p1.start()
        p0.join(); p1.join()

        for _ in range(2):
            seed, Q = q.get()
            print(f"Solver {seed}: Q = {Q:.10e}")
    finally:
        stop_mps()
```

## Important Notes

1. **Leave `CUDA_VISIBLE_DEVICES` unset in the clients**: A client's `CUDA_VISIBLE_DEVICES` is read relative to the devices the MPS daemon sees. With the daemon started on `CUDA_VISIBLE_DEVICES=2`, a client that also sets `CUDA_VISIBLE_DEVICES=2` gets a "no CUDA-capable device is detected" error (the MPS server log reports an invalid GPU ID), while a client with `CUDA_VISIBLE_DEVICES=0` or with the variable unset runs on GPU 2.

2. **Use `spawn`, not `fork`**: CUDA contexts are not fork-safe. Always use `mp.get_context("spawn")` when creating child processes.

3. **One daemon per GPU**: Each MPS daemon manages one GPU. To share multiple GPUs, start separate daemons with different pipe directories.

4. **Same-user only**: MPS shares the GPU among processes of the same user. Different users need separate MPS daemons.

5. **Scaling depends on GPU occupancy**: Small grids leave spare GPU capacity, allowing near-perfect scaling. Large grids that already saturate the GPU will see diminishing returns from MPS.

## Benchmark Results (NVIDIA A10, ds=1/40, continuous chain, RQM4)

Speedup is the throughput of two simultaneous runs relative to one run alone: $`2\, t_\text{single} / t_\text{per process}`$. A speedup $`S`$ therefore makes each process $`2/S`$ times slower than a single run; these factors are the ones in the table above. Each process runs the worker of [Usage from Python](#usage-from-python) with the grid set to 16^3 or 40^3 (`lx` = 4), repeating `compute_propagators` for about 10 s, with `OMP_NUM_THREADS` unset in a 4-CPU job. With `OMP_NUM_THREADS=2` a single 16^3 run takes half as long and MPS gives 1.47x at 16^3 (1.26x at 40^3).

### Same GPU, 2 processes

| Grid | Without MPS | With MPS |
|------|-------------|----------|
| 16^3 | 0.94x (slower than single) | **1.89x** speedup |
| 40^3 | 0.94x (slower than single) | **1.25x** speedup |

### Separate GPUs (MPS not needed)

| Grid | Speedup |
|------|---------|
| 40^3 | **2.0x** |

## Why Two Processes Do Not Run Faster Without MPS

![Kernel timeline of one and two runs on an A10, without and with MPS](../figures/cuda_mps_timeline_a10.png)

The figure shows Nsight Systems kernel traces of the benchmark above (A10, 16^3, one OpenMP thread per process). A single run already keeps the GPU busy in time: `nvidia-smi` reports 99 % GPU utilization, and kernels run 84 % of the time, with gaps shorter than 2 µs between consecutive kernels for most of the rest. Each kernel, however, launches only 8 thread blocks, so at most 8 of the 72 SMs have work; weighted by kernel time, 21 % of the SMs receive a block. GPU utilization counts the time during which any kernel runs, not how much of the GPU it occupies, so it does not measure spare capacity.

Without MPS the GPU runs the kernels of one process at a time. It switches to the other process when a time slice of about 1.85 ms ends or when the active process waits at a synchronization, and each switch leaves the GPU idle for about 90 µs (about 160 µs on an A100). A single run leaves no idle time for the other process to fill, so the switches only add idle time: 7 % at 16^3, hence the 0.94x of the table. With MPS the kernels of both processes run at the same time on different SMs (70 % of the time at 16^3), which gives 1.9x. At 40^3 a kernel launches 200 blocks and 75 % of the SMs already receive a block, so MPS gains less (1.25x).

Time slicing does help a program that leaves the GPU idle for long stretches: two processes that each alternate a burst of `compute_propagators` calls with a sleep of the same length gave 1.3x (A10) and 1.9x (A100) the throughput of one process without MPS. An L-FTS of a BCC melt (discrete chain, $`N = 90`$, 48^3 grid, LRAM compressor) is not such a program: two runs without MPS gave 1.0x on an A10 and an A100, while MPS gave 1.4x (A10) and 1.6x (A100) for two runs and 1.5x and 2.3x for four.
