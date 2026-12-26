from __future__ import annotations

import benchmark_bootstrap

import tyro
import time
import csv
import platform
import re
import json
import numpy as np
import numba as nb

from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Literal

from coupledbubble_control.models import CKM1D

from coupledbubble_control.backends import (
    BackendName,
    KernelVariant,
    CPUOpts
)

from coupledbubble_control.backends.common.solver_status import (
    SUCCESS,
    EVENT_TERMINAL
)

from kernel_prof import (
    SCENE_DICT,
    build_parameter_ranges,
    StepStats,
    Summary,
    print_step
)


@dataclass
class ProfilerConfig:

    scene_id: str = "2B_TYPICAL"
    num_systems: int = 1024
    seed: int = 11
    time_end: Optional[float] = None
    max_kernel_steps: int = 1_000_000
    warm_up_steps: int = 1
    measured_steps: int = 5
    debug: bool = False
    lin_solver: Literal["dense_lapack", "dense_gauss", "matrix_free"] = "dense_lapack"
    variant: Literal["batched", "batched_fused"] = "batched"

    # --- Batch size sweep ---

    batch_sizes: list[int] = field(
        default_factory=lambda: [
            1, 2, 4, 8, 16, 32,
            64, 128, 256, 512, 1024
        ]
    )

    include_full_batch: bool = True

    # --- Thread count sweep ---

    thread_counts: list[int] = field(
        default_factory=lambda: [1, 2, 4, 8]
    )

    # --- CPU options ---
    # Batch size and num_threads are overridden by the sweep.

    cpu_opts: CPUOpts = field(
        default_factory=CPUOpts
    )

    # --- Output ---

    save_file_name: Optional[str] = None

    def __post_init__(self):

        if self.num_systems < 1:
            raise ValueError("num_systems must be >= 1")

        if self.warm_up_steps < 1:
            raise ValueError("warm_up_steps must be >= 1")

        if self.measured_steps < 1:
            raise ValueError("measured_steps must be >= 1")

        if any(b < 1 for b in self.batch_sizes):
            raise ValueError("Invalid batch size")

        if any(n < 1 for n in self.thread_counts):
            raise ValueError("Invalid thread count")


def get_cpu_name():

    name = platform.processor()

    # Linux fallback
    if not name or name == platform.machine():

        cpuinfo = Path("/proc/cpuinfo")

        if cpuinfo.exists():

            for line in cpuinfo.read_text().splitlines():

                if line.startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    break

    return name or platform.machine()


def append_summary(config, row, device):

    if config.save_file_name is None:
        return

    device_tag = re.sub(
        r"[^a-zA-Z0-9_-]",
        "",
        device
    )

    out_dir = (
        Path(__file__).resolve().parent
        / "simu_times"
        / device_tag
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    file_path = out_dir / config.save_file_name

    exists = (
        file_path.exists()
        and file_path.stat().st_size > 0
    )

    with file_path.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(row.keys())
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)

    print(f"Saved: {file_path}")


def run_benchmark(
        model,
        config,
        batch_size,
        num_threads,
        T,
        device
    ):

    NS = config.num_systems

    # The same CPUOpts instance is held by the model.
    config.cpu_opts.batch_size = batch_size
    config.cpu_opts.num_threads = num_threads

    num_batches = (
        NS + batch_size - 1
    ) // batch_size

    print("\n" + "=" * 70)

    print("CKM1D CPU batch benchmark")

    print("-" * 70)

    print("Scene:         ", config.scene_id)
    print("Num systems:   ", NS)
    print("Batch size:    ", batch_size)
    print("Num batches:   ", num_batches)
    print("Num threads:   ", num_threads)
    print("Seed:          ", config.seed)
    print("Time horizon:  ", T)
    print("Fastmath:      ", config.cpu_opts.fastmath)
    print("Parallel:      ", config.cpu_opts.parallel)

    print("=" * 70)

    # --------------------------------------------------------
    # ---------------- WARM-UP -------------------------------
    # --------------------------------------------------------

    print("Warm-up started")

    warmup_start = time.perf_counter()

    for step in range(config.warm_up_steps):

        model.solve(
            max_steps=config.max_kernel_steps,
            benchmark=True,
            debug=config.debug,
            sync_from_host=True,
            sync_to_host=False
        )

    warmup_time = (
        time.perf_counter() - warmup_start
    )

    print(
        f"Warm-up finished: {warmup_time:.3f} s"
    )

    # --------------------------------------------------------
    # ---------------- MEASUREMENT ---------------------------
    # --------------------------------------------------------

    step_stats = []
    wall_times = []
    successful_counts = []
    event_counts = []
    total_steps = []
    rejected_steps = []
    max_steps = []
    batch_utilizations = []

    # Store runtime buffer references
    db = model.runtime.device_buffers

    print("\nMeasurement started")

    for step in range(1, config.measured_steps + 1):

        start_time = time.perf_counter()

        run_times = model.solve(
            max_steps=config.max_kernel_steps,
            benchmark=True,
            debug=False,
            sync_from_host=True,
            sync_to_host=False
        )

        wall_time = (time.perf_counter() - start_time)
        stats = StepStats(step, run_times)
        step_stats.append(stats)
        wall_times.append(wall_time)

        print_step(
            step,
            config.measured_steps,
            stats
        )

        # --------------------------------------------
        # -------- SOLVER STATUS / WORKLOAD ----------
        # --------------------------------------------
        flags = db.status.status_flags
        steps = db.status.total_steps
        rejected = db.status.rejected_steps
        successful_counts.append(int(np.sum(flags == SUCCESS)))
        event_counts.append(int(np.sum(flags == EVENT_TERMINAL)))
        total_steps.append(int(np.sum(steps, dtype=np.int64)))
        rejected_steps.append(int(np.sum(rejected, dtype=np.int64)))
        max_steps.append(int(np.max(steps)))

        # --------------------------------------------
        # ----------- BATCH UTILIZATION --------------
        # --------------------------------------------
        useful_iterations = 0
        available_iterations = 0

        for lo in range(0, NS, batch_size):
            hi = min(lo + batch_size, NS)
            local_steps = steps[lo:hi]
            useful_iterations += int(np.sum(local_steps, dtype=np.int64))
            available_iterations += ((hi - lo) * int(np.max(local_steps)))

        utilization = (
            useful_iterations / available_iterations
            if available_iterations > 0
            else 0.0
        )

        batch_utilizations.append(utilization)

    # --------------------------------------------------------
    # ---------------- SUMMARY -------------------------------
    # --------------------------------------------------------

    summary = Summary(step_stats, float(np.sum(wall_times)))
    mean_time = summary.mean_step_time_s
    mean_total_steps = float(np.mean(total_steps))
    mean_rejected_steps = float(np.mean(rejected_steps))
    mean_success = float(np.mean(successful_counts))
    mean_events = float(np.mean(event_counts))

    mean_failed = NS - mean_success - mean_events

    rejection_ratio = (
        mean_rejected_steps / mean_total_steps
        if mean_total_steps > 0
        else 0.0
    )

    throughput = NS / mean_time

    successful_throughput = (
        mean_success / mean_time
    )

    rk_attempt_throughput = (
        mean_total_steps / mean_time
    )

    batch_utilization = float(
        np.mean(batch_utilizations)
    )

    status_values, status_counts = np.unique(
        db.status.status_flags,
        return_counts=True
    )

    last_status_counts = {
        str(int(value)): int(count)
        for value, count in zip(
            status_values,
            status_counts
        )
    }

    print("\n" + "-" * 70)
    print(f"Mean kernel time:       {mean_time:.6f} s")
    print(f"Std kernel time:        {summary.std_step_time_s:.6f} s")
    print(f"Min kernel time:        {summary.min_step_time_s:.6f} s")
    print(f"Max kernel time:        {summary.max_step_time_s:.6f} s")
    print(f"Mean solve wall time:   {np.mean(wall_times):.6f} s")
    print(f"Systems / second:       {throughput:.2f}")
    print(f"Successful systems/s:   {successful_throughput:.2f}")
    print(f"RK attempts / second:   {rk_attempt_throughput:.2f}")
    print(f"Mean total steps:       {mean_total_steps:.2f}")
    print(f"Mean rejected steps:    {mean_rejected_steps:.2f}")
    print(f"Rejection ratio:        {100*rejection_ratio:.2f} %")
    print(f"Successful systems:     {mean_success:.2f} / {NS}")
    print(f"Terminal events:        {mean_events:.2f}")
    print(f"Failed systems:         {mean_failed:.2f}")
    print(f"Batch utilization:      {100*batch_utilization:.2f} %")

    if mean_failed > 0:
        print("[WARN] Some systems failed to integrate.")

    print("-" * 70)

    # --------------------------------------------------------
    # ---------------- EXPORT -------------------------------
    # --------------------------------------------------------

    row = {
        "scene_id": config.scene_id,
        "backend": BackendName.NUMBA_CPU.value,
        "variant": config.variant,
        "lin_solver": config.lin_solver,
        "device": device,
        "numba_version": nb.__version__,
        "num_systems": NS,
        "batch_size": batch_size,
        "num_batches": num_batches,
        "num_threads": num_threads,
        "parallel": config.cpu_opts.parallel,
        "fastmath": config.cpu_opts.fastmath,
        "seed": config.seed,
        "time_end": T,
        "max_kernel_steps": config.max_kernel_steps,
        "warm_up_steps": config.warm_up_steps,
        "measured_steps": config.measured_steps,
        "warmup_time_s": warmup_time,
        "mean_step_time_s": mean_time,
        "std_step_time_s": summary.std_step_time_s,
        "min_step_time_s": summary.min_step_time_s,
        "max_step_time_s": summary.max_step_time_s,
        "mean_wall_time_s": float(np.mean(wall_times)),
        "mean_total_steps": mean_total_steps,
        "mean_rejected_steps": mean_rejected_steps,
        "mean_max_steps": float(np.mean(max_steps)),

        "rejection_ratio": rejection_ratio,

        "mean_successful_systems": mean_success,
        "mean_event_systems": mean_events,
        "mean_failed_systems": mean_failed,

        "systems_per_second": throughput,
        "successful_systems_per_second": successful_throughput,
        "rk_attempts_per_second": rk_attempt_throughput,

        "batch_utilization": batch_utilization,

        "last_status_counts": json.dumps(last_status_counts)
    }

    append_summary(
        config,
        row,
        device
    )

    return row


if __name__ == "__main__":
    config = tyro.cli(ProfilerConfig)
    if config.scene_id not in SCENE_DICT:
        raise ValueError(
            f"Unknown scene_id: {config.scene_id}\n"
            f"Available scenes: {list(SCENE_DICT)}"
        )

    scene_parameters = SCENE_DICT[config.scene_id]

    NS = config.num_systems
    UPS = len(scene_parameters.R0)
    NK = len(scene_parameters.PA)
    AC = "SW_A"
    NDO = 0

    T = (
        scene_parameters.T
        if config.time_end is None
        else config.time_end
    )

    if T <= 0:
        raise ValueError("time_end must be positive")

    device = get_cpu_name()

    # --------------------------------------------------------
    # ---------------- PREPARE SWEEP -------------------------
    # --------------------------------------------------------

    batch_sizes = sorted({
        bs for bs in config.batch_sizes
        if bs <= NS
    })

    if config.include_full_batch:

        batch_sizes = sorted(
            set(batch_sizes + [NS])
        )

    max_threads = nb.config.NUMBA_NUM_THREADS # pyright: ignore[reportAttributeAccessIssue]

    thread_counts = sorted({
        nt for nt in config.thread_counts
        if nt <= max_threads
    })

    if not config.cpu_opts.parallel:

        thread_counts = [1]

    if not batch_sizes:
        raise ValueError("No valid batch sizes")

    if not thread_counts:
        raise ValueError("No valid thread counts")

    print("CPU:", device)
    print("Available Numba threads:", max_threads)

    print("Batch sizes:", batch_sizes)
    print("Thread counts:", thread_counts)

    print(
        "Number of configurations:",
        len(batch_sizes) * len(thread_counts)
    )

    # --------------------------------------------------------
    # ---------------- PHYSICAL PARAMETERS -------------------
    # --------------------------------------------------------

    R0, X0, \
    PA, FR, PS = build_parameter_ranges(
        config,
        scene_parameters
    )

    REF_FREQ = scene_parameters.FR[0].values[0]

    # Initial execution configuration
    config.cpu_opts.batch_size = batch_sizes[0]
    config.cpu_opts.num_threads = thread_counts[0]

    # --------------------------------------------------------
    # ---------------- INITIALIZE MODEL ----------------------
    # --------------------------------------------------------

    model = CKM1D(
        num_systems=NS,
        systems_per_block=1,
        units_per_system=UPS,
        num_components=NK,
        acoustic_field=AC,
        num_stored_points=NDO,
        R0=R0,
        PA=PA,
        FR=FR,
        PS=PS,
        REF_FREQ=REF_FREQ,
        backend=BackendName.NUMBA_CPU,
        variant=KernelVariant(config.variant),
        cpu_opts=config.cpu_opts,
        lin_solver=config.lin_solver
    )

    hb = model.runtime.host_buffers
    hb.state.time_end[:] = T
    hb.state.actual_state[1, :, :UPS] = X0

    # --------------------------------------------------------
    # ---------------- RUN SWEEP -----------------------------
    # --------------------------------------------------------

    results = []

    for num_threads in thread_counts:

        for batch_size in batch_sizes:

            row = run_benchmark(
                model,
                config,
                batch_size,
                num_threads,
                T,
                device
            )

            results.append(row)

    # --------------------------------------------------------
    # ---------------- FINAL SUMMARY -------------------------
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("FINAL BENCHMARK SUMMARY")

    print("=" * 70)

    print(
        f"{'Threads':>8}"
        f"{'Batch':>8}"
        f"{'Time [ms]':>14}"
        f"{'Env/s':>14}"
        f"{'Batch util.':>14}"
        f"{'Failures':>12}"
    )

    for row in results:

        print(
            f"{row['num_threads']:8d}"
            f"{row['batch_size']:8d}"
            f"{row['mean_step_time_s']*1000:14.3f}"
            f"{row['systems_per_second']:14.2f}"
            f"{row['batch_utilization']*100:13.2f}%"
            f"{row['mean_failed_systems']:12.2f}"
        )

    valid_results = [
        row for row in results
        if row["mean_failed_systems"] == 0
    ]

    if valid_results:

        best = min(
            valid_results,
            key=lambda row: row["mean_step_time_s"]
        )

        print("\nBest configuration:")

        print("Batch size:", best["batch_size"])
        print("Num threads:", best["num_threads"])

        print(
            f"Mean time: "
            f"{best['mean_step_time_s']*1000:.3f} ms"
        )

        print(
            f"Throughput: "
            f"{best['systems_per_second']:.2f} env/s"
        )

    else:
        print("\n[WARN] No failure-free configuration.")