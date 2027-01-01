from __future__ import annotations

import dev_bootstap

import sys
import csv
import io
import time
import tyro
import numpy as np

from pathlib import Path
from contextlib import redirect_stdout
from dataclasses import dataclass, field, replace
from typing import Literal, Optional

from coupledbubble_control.models import (
    CKM1D,
    MaterialProperties
)

from coupledbubble_control.backends import (
    BackendName,
    KernelVariant,
    CPUOpts
)

from coupledbubble_control.backends.common.solver_status import (
    SUCCESS,
    EVENT_TERMINAL
)

# ------------------------------------------------------------
# ---------------- EXISTING SCENE DEFINITIONS ----------------
# ------------------------------------------------------------

from verify_CKM1D_pointwise_fixed_ups import (
    SCENE_DICT as POINTWISE_SCENES
)

from verify_CKM1D_paramstudy import (
    SCENE_DICT as PARAMSTUDY_SCENES,
    build_parameter_ranges as build_paramstudy_ranges
)

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent / "benchmarks")
)

from scripts.benchmarks.kernel_prof import (
    SCENE_DICT as BENCHMARK_SCENES,
    build_parameter_ranges as build_benchmark_ranges
)


SCENES = (
    "2B_TYPICAL",
    "4-a",
    "4B_PA1_CASE1"
)

METHODS = {
    "gpu": (
        BackendName.NUMBA,
        KernelVariant.WARP,
        "matrix_free"
    ),
    "cpu_matrix_free": (
        BackendName.NUMBA_CPU,
        KernelVariant.BATCHED,
        "matrix_free"
    ),
    "cpu_gauss": (
        BackendName.NUMBA_CPU,
        KernelVariant.BATCHED,
        "dense_gauss"
    ),
    "cpu_lapack": (
        BackendName.NUMBA_CPU,
        KernelVariant.BATCHED,
        "dense_lapack"
    ),
    "cpu_fused_gauss": (
        BackendName.NUMBA_CPU,
        KernelVariant.BATCHED_FUSED,
        "dense_gauss"
    ),
    "cpu_fused_matrix_free": (
        BackendName.NUMBA_CPU,
        KernelVariant.BATCHED_FUSED,
        "matrix_free"
    )
}

STATE_NAMES = ("R", "X", "U", "V")

TIME_TOL = 1.0e-12
NORM_FLOOR = 1.0e-12


@dataclass
class Config:

    scene_id: Literal[
        "all",
        "2B_TYPICAL",
        "4-a",
        "4B_PA1_CASE1"
    ] = "all"

    num_systems: int = 16
    systems_per_block: int = 16

    num_checkpoints: int = 128
    time_end: Optional[float] = None

    max_steps: int = 100_000
    kernel_steps: int = 8192

    seed: int = 11

    methods: list[str] = field(
        default_factory=lambda: list(METHODS)
    )

    cpu_opts: CPUOpts = field(
        default_factory=lambda: CPUOpts(
            batch_size=8,
            num_threads=2,
            fastmath=False,
            parallel=True
        )
    )

    save_results: bool = True
    output: Optional[str] = None

    def __post_init__(self):

        if self.num_systems < 1:
            raise ValueError("Invalid num_systems")

        if self.num_checkpoints < 1:
            raise ValueError("Invalid num_checkpoints")

        if self.systems_per_block < 1:
            raise ValueError("Invalid systems_per_block")

        if self.time_end is not None and self.time_end <= 0:
            raise ValueError("Invalid time_end")

        if self.max_steps < 1 or self.kernel_steps < 1:
            raise ValueError("Invalid step limits")

        if len(set(self.methods)) < 2:
            raise ValueError("Select at least two methods")

        if any(m not in METHODS for m in self.methods):
            raise ValueError(
                f"Available methods: {list(METHODS)}"
            )

        if self.cpu_opts.fastmath:
            raise ValueError(
                "Use fastmath=False during verification"
            )


@dataclass
class Case:

    R0: np.ndarray
    X0: np.ndarray

    PA: np.ndarray
    FR: np.ndarray
    PS: np.ndarray

    ref_freq: float
    acoustic_field: str
    time_end: float

    @property
    def ns(self):
        return self.R0.shape[0]

    @property
    def ups(self):
        return self.R0.shape[1]

    @property
    def nk(self):
        return self.PA.shape[0]


@dataclass
class Result:

    method: str

    # (N_CHECKPOINTS, SD, NS, UPS)
    samples: np.ndarray

    # (N_CHECKPOINTS, NS)
    valid: np.ndarray

    # Final solver status
    status: np.ndarray
    final_time: np.ndarray
    final_event: np.ndarray

    elapsed_s: float


# ------------------------------------------------------------
# ---------------- BUILD PHYSICAL CASE -----------------------
# ------------------------------------------------------------

def build_case(config, scene_id):

    NS = config.num_systems

    if scene_id == "4-a":

        scene = POINTWISE_SCENES[scene_id]

        R0 = np.tile(
            np.asarray(scene.R0, dtype=np.float64),
            (NS, 1)
        )

        X0 = np.zeros_like(R0)

        REF_FREQ = scene.FREQ

        LR = (
            MaterialProperties.CL
            / (REF_FREQ * 1000.0)
        )

        X0[:, 1] = scene.D0 * 1.0e-6 / LR

        PA = np.full(
            (1, NS),
            scene.PA0,
            dtype=np.float64
        )

        FR = np.full(
            (1, NS),
            scene.FREQ,
            dtype=np.float64
        )

        PS = np.zeros_like(PA)

        AC = "CONST"
        T = scene.T

    elif scene_id == "4B_PA1_CASE1":

        scene = PARAMSTUDY_SCENES[scene_id]

        R0, X0, PA, FR, PS = build_paramstudy_ranges(
            config,
            scene
        )

        REF_FREQ = scene.FR[0].values[0]

        AC = "SW_A"

        # Shortened verification horizon
        T = 5.0

    elif scene_id == "2B_TYPICAL":

        scene = BENCHMARK_SCENES[scene_id]

        R0, X0, PA, FR, PS = build_benchmark_ranges(
            config,
            scene
        )

        REF_FREQ = scene.FR[0].values[0]

        AC = "SW_A"
        T = scene.T

    else:

        raise ValueError(f"Unknown scene: {scene_id}")

    if config.time_end is not None:
        T = config.time_end

    return Case(
        R0=R0,
        X0=X0,
        PA=PA,
        FR=FR,
        PS=PS,
        ref_freq=REF_FREQ,
        acoustic_field=AC,
        time_end=T
    )


# ------------------------------------------------------------
# ---------------- RUN BACKEND -------------------------------
# ------------------------------------------------------------

def run_backend(config, case, method, checkpoints):

    backend, variant, lin_solver = METHODS[method]

    is_cpu = backend == BackendName.NUMBA_CPU

    model = CKM1D(
        num_systems=case.ns,

        systems_per_block=(
            1 if is_cpu
            else config.systems_per_block
        ),

        units_per_system=case.ups,
        num_components=case.nk,

        acoustic_field=case.acoustic_field,

        # No dense output!
        num_stored_points=0,

        R0=case.R0.copy(),
        PA=case.PA.copy(),
        FR=case.FR.copy(),
        PS=case.PS.copy(),

        REF_FREQ=case.ref_freq,

        backend=backend,
        variant=variant,
        lin_solver=lin_solver, # pyright: ignore[reportArgumentType]

        cpu_opts=replace(config.cpu_opts),

        cuda_mode="release",
        compiler="nvrtc",
        max_registers=192,
        fastmath=False
    )

    hb = model.runtime.host_buffers

    # Initial state
    hb.state.actual_state[1, :, :case.ups] = case.X0

    # Number of prescribed output times
    NC = len(checkpoints)

    samples = np.full(
        (NC, 4, case.ns, case.ups),
        np.nan,
        dtype=np.float64
    )

    valid = np.zeros(
        (NC, case.ns),
        dtype=np.bool_
    )

    etol = model._solver_spec.etol

    print(f"\nRunning: {method}")

    start_time = time.perf_counter()

    for k, target_time in enumerate(checkpoints):

        hb.state.time_end[:] = target_time

        # Suppress the CUDA wrapper's iter-nb messages.
        with redirect_stdout(io.StringIO()):

            model.solve(
                max_steps=config.max_steps,
                kernel_steps=config.kernel_steps,
                sync_from_host=True,
                sync_to_host=True,
                benchmark=False,
                debug=False
            )

        db = model.runtime.device_buffers

        # Model.solve currently does not synchronize
        # status buffers automatically.
        model.buffer_ops.sync_to_host(
            src_buf=db.status, # pyright: ignore[reportOptionalMemberAccess]
            dst_buf=hb.status
        )

        flags = hb.status.status_flags
        times = hb.state.actual_time

        x = hb.state.actual_state[:, :, :case.ups]

        # Verify solver status
        completed = (
            (flags == SUCCESS)
            | (flags == EVENT_TERMINAL)
        )

        if not np.all(completed):

            values, counts = np.unique(
                flags,
                return_counts=True
            )

            raise RuntimeError(
                f"{method}: integration failed at "
                f"checkpoint {k+1}/{NC}. "
                f"Status: "
                f"{dict(zip(values.tolist(), counts.tolist()))}"
            )

        if not np.all(np.isfinite(x)):
            raise RuntimeError(f"{method}: non-finite state")

        if not np.all(np.isfinite(times)):
            raise RuntimeError(f"{method}: non-finite time")

        # A sample is valid only if the actual time
        # corresponds to the requested checkpoint.
        reached = np.abs(
            times - target_time
        ) <= TIME_TOL

        if np.any((flags == SUCCESS) & ~reached):
            raise RuntimeError(
                f"{method}: SUCCESS without reaching target time"
            )

        samples[k] = x
        valid[k] = reached

        # No more integration is needed if every
        # system has been terminated by an event.
        if np.all(flags == EVENT_TERMINAL):
            break

    elapsed_s = time.perf_counter() - start_time

    flags = hb.status.status_flags.copy()
    final_time = hb.state.actual_time.copy()
    final_event = hb.status.actual_event.copy()

    if not np.all(np.isfinite(final_event)):
        raise RuntimeError(
            f"{method}: non-finite event value"
        )

    # ---------------- EVENT VERIFICATION ----------------

    event_mask = flags == EVENT_TERMINAL

    if np.any(event_mask):

        max_event = np.max(
            np.abs(final_event[event_mask])
        )

        if max_event >= etol:

            raise RuntimeError(
                f"{method}: event tolerance violated: "
                f"{max_event:.6e}"
            )

    # Independent evaluation of the final event function
    if case.ups > 1:

        x_final = hb.state.actual_state[:, :, :case.ups]

        up = hb.params.unit_params[:, :, :case.ups]

        r = x_final[0] * up[12]
        p = x_final[1]

        gaps = (
            np.abs(p[:, 1:] - p[:, :-1])
            - 1.1 * (r[:, 1:] + r[:, :-1])
        )

        g_check = np.min(gaps, axis=1)

        np.testing.assert_allclose(
            final_event,
            g_check,
            rtol=1e-12,
            atol=1e-13,
            err_msg=f"{method}: inconsistent event buffer"
        )

    print(f"  Successful systems: {np.sum(flags == SUCCESS)}")
    print(f"  Event terminated:   {np.sum(event_mask)}")

    print(f"  Valid samples:      {np.sum(valid)}")

    print(
        f"  Final time range:   "
        f"{final_time.min():.9f} - "
        f"{final_time.max():.9f}"
    )

    print(f"  Wall time + JIT:    {elapsed_s:.3f} s")

    return Result(
        method=method,
        samples=samples,
        valid=valid,
        status=flags,
        final_time=final_time,
        final_event=final_event,
        elapsed_s=elapsed_s
    )


# ------------------------------------------------------------
# ---------------- COMPARE BACKENDS --------------------------
# ------------------------------------------------------------

def max_event_residual(result):

    mask = result.status == EVENT_TERMINAL

    if not np.any(mask):
        return None

    return float(
        np.max(np.abs(result.final_event[mask]))
    )


def compare_results(
        scene_id,
        reference,
        result,
        case
    ):

    common = reference.valid & result.valid

    # Number of valid system-time pairs.
    n_common = int(np.sum(common))

    status_mismatches = int(
        np.sum(reference.status != result.status)
    )

    final_time_error = float(
        np.max(
            np.abs(
                result.final_time
                - reference.final_time
            )
        )
    )

    both_events = (
        (reference.status == EVENT_TERMINAL)
        & (result.status == EVENT_TERMINAL)
    )

    event_time_error = None

    if np.any(both_events):

        event_time_error = float(
            np.max(
                np.abs(
                    result.final_time[both_events]
                    - reference.final_time[both_events]
                )
            )
        )

    row = {
        "scene_id": scene_id,
        "num_systems": case.ns,
        "units_per_system": case.ups,
        "time_end": case.time_end,

        "reference": reference.method,
        "method": result.method,

        "reference_success": int(
            np.sum(reference.status == SUCCESS)
        ),

        "method_success": int(
            np.sum(result.status == SUCCESS)
        ),

        "reference_events": int(
            np.sum(reference.status == EVENT_TERMINAL)
        ),

        "method_events": int(
            np.sum(result.status == EVENT_TERMINAL)
        ),

        "status_mismatches": status_mismatches,

        "reference_valid_samples": int(
            np.sum(reference.valid)
        ),

        "method_valid_samples": int(
            np.sum(result.valid)
        ),

        "common_samples": n_common,

        "max_final_time_error": final_time_error,
        "max_event_time_error": event_time_error,

        "reference_max_event_residual":
            max_event_residual(reference),

        "method_max_event_residual":
            max_event_residual(result)
    }

    print(
        f"\n--- {result.method} vs "
        f"{reference.method} ---"
    )

    print(f"Status mismatches:    {status_mismatches}")
    print(f"Common samples:       {n_common}")
    print(f"Max final time error: {final_time_error:.6e}")

    if event_time_error is not None:

        print(
            f"Max event time error: "
            f"{event_time_error:.6e}"
        )

    print(
        f"{'State':>8}"
        f"{'Max abs error':>18}"
        f"{'RMSE':>18}"
        f"{'NRMSE':>18}"
    )

    if n_common > 0:

        # Original layout:
        # (NC, SD, NS, UPS)
        #
        # After moveaxis:
        # (NC, NS, SD, UPS)
        #
        # After boolean masking:
        # (N_COMMON, SD, UPS)

        x_ref = np.moveaxis(
            reference.samples,
            1, 2
        )[common]

        x = np.moveaxis(
            result.samples,
            1, 2
        )[common]

        diff = x - x_ref

        max_abs = np.max(
            np.abs(diff),
            axis=(0, 2)
        )

        rmse = np.sqrt(
            np.mean(
                diff * diff,
                axis=(0, 2)
            )
        )

        scale = np.maximum(
            np.max(
                np.abs(x_ref),
                axis=(0, 2)
            ),
            NORM_FLOOR
        )

        nrmse = rmse / scale

        for j, name in enumerate(STATE_NAMES):

            row[f"max_abs_{name}"] = float(max_abs[j])
            row[f"rmse_{name}"] = float(rmse[j])
            row[f"nrmse_{name}"] = float(nrmse[j])

            print(
                f"{name:>8}"
                f"{max_abs[j]:18.6e}"
                f"{rmse[j]:18.6e}"
                f"{nrmse[j]:18.6e}"
            )

    else:

        print("No common checkpoint samples.")

        for name in STATE_NAMES:

            row[f"max_abs_{name}"] = None
            row[f"rmse_{name}"] = None
            row[f"nrmse_{name}"] = None

    return row


# ------------------------------------------------------------
# ---------------- VERIFICATION DRIVER -----------------------
# ------------------------------------------------------------

def verify_scene(config, scene_id):

    case = build_case(config, scene_id)

    if "gpu" in config.methods:

        tile = 1 << (case.ups - 1).bit_length()

        block_size = config.systems_per_block * tile

        if block_size % 32 != 0:
            raise ValueError(
                "Use full CUDA warps for verification"
            )

        if case.ns % config.systems_per_block != 0:
            raise ValueError(
                "Use complete CUDA blocks for verification"
            )

    checkpoints = np.linspace(
        0.0,
        case.time_end,
        config.num_checkpoints + 1,
        dtype=np.float64
    )[1:]

    print("\n" + "=" * 70)
    print(f"Scene:          {scene_id}")
    print(f"Num systems:    {case.ns}")
    print(f"Units / system: {case.ups}")
    print(f"Time horizon:   {case.time_end}")
    print(f"Checkpoints:    {len(checkpoints)}")
    print("=" * 70)

    results = {}

    for method in config.methods:

        results[method] = run_backend(
            config,
            case,
            method,
            checkpoints
        )

    reference_name = (
        "gpu"
        if "gpu" in results
        else config.methods[0]
    )

    reference = results[reference_name]

    rows = []

    for method, result in results.items():

        if method == reference_name:
            continue

        rows.append(
            compare_results(
                scene_id,
                reference,
                result,
                case
            )
        )

    # Direct comparison of iterative and dense
    # CPU linear solvers.
    if (
        "cpu_matrix_free" in results
        and "cpu_gauss" in results
        and reference_name not in (
            "cpu_matrix_free",
            "cpu_gauss"
        )
    ):

        rows.append(
            compare_results(
                scene_id,
                results["cpu_gauss"],
                results["cpu_matrix_free"],
                case
            )
        )

    return rows


def save_csv(rows, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {path}")


def main():

    config = tyro.cli(Config)

    scene_ids = (
        SCENES
        if config.scene_id == "all"
        else (config.scene_id,)
    )

    output = (
        Path(config.output)
        if config.output is not None
        else Path(__file__).resolve().parent / (
            f"CKM1D_backend_verification_"
            f"{config.scene_id}.csv"
        )
    )

    rows = []

    for scene_id in scene_ids:

        rows.extend(
            verify_scene(config, scene_id)
        )

        # Save after each completed scene.
        if config.save_results:
            save_csv(rows, output)

    total_mismatches = sum(
        row["status_mismatches"]
        for row in rows
    )

    print("\n" + "=" * 70)
    print("VERIFICATION FINISHED")
    print(f"Comparisons:      {len(rows)}")
    print(f"Status mismatches: {total_mismatches}")

    if total_mismatches == 0:
        print("[CHECK] All solver statuses match.")
    else:
        print("[WARN] Different termination statuses.")

    print("=" * 70)


if __name__ == "__main__":
    main()
