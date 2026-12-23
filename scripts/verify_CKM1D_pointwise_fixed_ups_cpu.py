from __future__ import annotations

import dev_bootstap
import tyro
import time
import json
import platform
import numpy as np

from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, Literal

from coupledbubble_control.models import (
    CKM1D,
    MaterialProperties
)

from coupledbubble_control.backends import (
    BackendName,
    KernelVariant,
    CPUOpts
)

from coupledbubble_control.backends.common.solver_status import SUCCESS, EVENT_TERMINAL

from verify_CKM1D_pointwise_fixed_ups import SCENE_DICT


@dataclass
class Config:
    scene_id: Literal[
        "2-a", "2-b", "2-c", "2-d", "2-e", "2-f",
        "3-a", "3-b", "4-a", "4-b"
    ] = "4-a"
    num_systems: int = 8
    num_dense_output: int = 2048
    main_system: int = 0
    time_end: Optional[float] = None
    max_steps: int = 1_000_000
    plot_results: bool = True
    save_results: bool = True
    cpu_opts: CPUOpts = field(default_factory=CPUOpts)
    lin_solver: Literal["dense_lapack", "dense_gauss", "matrix_free"] = "dense_lapack"

    def __post_init__(self):
        if self.num_systems < 1:
            raise ValueError("num_systems must be >= 1")

        if self.num_dense_output < 1:
            raise ValueError("num_dense_output must be >= 1")

        if not 0 <= self.main_system < self.num_systems:
            self.main_system = 0


def get_cpu_name():
    return platform.processor() or platform.machine()


def print_status(model):

    db = model.runtime.device_buffers
    flags = db.status.status_flags

    values, counts = np.unique(flags, return_counts=True)

    print("\n--- Solver status ---")

    for value, count in zip(values, counts):
        print(f"Status {value:3d}: {count:6d} systems")

    print("Successful systems:", np.sum(flags == SUCCESS))
    print("Total steps:", np.sum(db.status.total_steps))
    print("Rejected steps:", np.sum(db.status.rejected_steps))

    print("Mean steps per system:", np.mean(db.status.total_steps))

    print("Maximum steps per system:", np.max(db.status.total_steps))


def plot_trajectory(db, main, R0, LR, title):

    import matplotlib.pyplot as plt

    UPS = len(R0)
    npts = int(db.dense_index[main])

    if npts == 0:
        print("[WARN] No dense output to plot.")
        return

    fig, axes = plt.subplots(
        3, 1,
        figsize=(8, 8),
        sharex=True
    )

    t = db.dense_time[:npts, main]

    R_um = (
        db.dense_state[:npts, 0, main, :UPS]
        * R0
    )

    X_um = (
        db.dense_state[:npts, 1, main, :UPS]
        * LR * 1e6
    )

    for u in range(UPS):

        axes[0].plot(
            t, R_um[:, u],
            label=f"Bubble {u}"
        )

        axes[1].plot(
            t, X_um[:, u],
            label=f"Bubble {u}"
        )

        if u < UPS - 1:

            axes[2].plot(
                t,
                R_um[:, u+1] + R_um[:, u],
                label=f"R{u+1} + R{u}"
            )

            axes[2].plot(
                t,
                X_um[:, u+1] - X_um[:, u],
                label=f"x{u+1} - x{u}"
            )

    axes[0].set_ylabel("Radius [µm]")
    axes[1].set_ylabel("Position [µm]")
    axes[2].set_ylabel("Rj+Ri & Dji [µm]")
    axes[2].set_xlabel("Acoustic cycles")

    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    fig.suptitle(title)
    fig.tight_layout()

    return fig


if __name__ == "__main__":
    config = tyro.cli(Config)
    scene_parameters = SCENE_DICT[config.scene_id]
    BACKEND = BackendName.NUMBA_CPU
    VARIANT = KernelVariant.BATCHED
    NS = config.num_systems
    UPS = len(scene_parameters.R0)
    NK = 1
    AC = "CONST"
    NDO = config.num_dense_output
    T = scene_parameters.T if config.time_end is None else config.time_end

    # --- Physical parameters ---

    R0 = np.tile(
        np.array(scene_parameters.R0, dtype=np.float64),
        (NS, 1)
    )

    PA = np.full((NK, NS), scene_parameters.PA0, dtype=np.float64)
    FR = np.full((NK, NS), scene_parameters.FREQ, dtype=np.float64)
    PS = np.zeros((NK, NS), dtype=np.float64)
    CL = MaterialProperties.CL
    LR = CL / (scene_parameters.FREQ * 1000)
    REF_FREQ = scene_parameters.FREQ

    device = get_cpu_name()

    # --- Initialize model ---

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
        backend=BACKEND,
        variant=VARIANT,
        cpu_opts=config.cpu_opts,
        lin_solver=config.lin_solver
    )

    # --- Initialize host buffers ---
    hb = model.runtime.host_buffers
    hb.state.time_end[:] = T
    hb.state.actual_state[1, :, 1] = scene_parameters.D0 * 1e-6 / LR

    # --- Run simulation ---
    start_time = time.perf_counter()
    model.solve(
        max_steps=config.max_steps,
        kernel_steps=8192,
        sync_from_host=True,
        sync_to_host=True,
        benchmark=True,
        debug=False
    )

    simulation_time = time.perf_counter() - start_time
    print(f"\nSimulation time (including JIT): " f"{simulation_time:.3f} s")
    print_status(model)

    # CHECK CORRECTNESS
    main = config.main_system
    db = hb.dense
    # 1) dense_index valdity range
    di = db.dense_index.astype(np.int64)
    assert np.all(di >= 0)
    assert np.all(di <= NDO)

    unique_counts, unique_freq = np.unique(di, return_counts=True)

    if unique_counts.size == 1:
        print(
            f"[CHECK] All systems have identical "
            f"dense_index = {unique_counts[0]}"
        )

    else:
        print("[WARN] dense_index differs across systems.")
        for count, freq in zip(unique_counts, unique_freq):
            print(f"  {count:6d} -> {freq:6d}")

    npts = int(di.min())
    assert npts > 0, f"No dense output points stored (npts={npts})."

    if npts > 0:
        t_ref = db.dense_time[:npts, main]
        t_all = db.dense_time[:npts, :]
        max_time_dev = np.max(np.abs(t_all - t_ref[:, None]))
        print(f"[CHECK] Max time deviation: {max_time_dev:.3e}")

        if max_time_dev <= 1e-16:
            state_ref = db.dense_state[:npts, :, main, :UPS]
            worst_abs = 0.0
            worst_rel = 0.0
            abs_tol = 1e-12
            rel_tol = 1e-12

            for s in range(NS):
                if s == main:
                    continue

                state_cur = db.dense_state[:npts, :, s, :UPS]
                diff = np.abs(state_cur - state_ref)
                denom = np.maximum(np.abs(state_ref), abs_tol)
                worst_abs = max(worst_abs, float(np.max(diff)))
                worst_rel = max(worst_rel, float(np.max(diff / denom)))

            print(f"[CHECK] Worst absolute error: {worst_abs:.3e}")
            print(f"[CHECK] Worst relative error: {worst_rel:.3e}")

            if worst_abs > abs_tol and worst_rel > rel_tol:
                print("[WARN] State consistency check failed.")

        else:
            print("[WARN] Time grids differ.")

    else:
        print("[WARN] Some systems have no dense output.")

    db_dev = model.runtime.device_buffers
    flags = db_dev.status.status_flags      # pyright: ignore[reportOptionalMemberAccess]
    events = db_dev.status.actual_event     # pyright: ignore[reportOptionalMemberAccess]
    times = db_dev.state.actual_time    # pyright: ignore[reportOptionalMemberAccess]
    event_mask = flags == EVENT_TERMINAL

    print("\n--- Event verification ---")

    print( "Event terminated systems:", np.sum(event_mask))

    if np.any(event_mask):
        print("Maximum absolute event value:", np.max(np.abs(events[event_mask])))
        print("Minimum termination time:", np.min(times[event_mask]))
        print("Maximum termination time:", np.max(times[event_mask]))

        assert np.all(
            np.abs(events[event_mask])
            < model._solver_spec.etol
        )

    else:
        print("No terminal events detected.")

    if UPS > 1:
        x_final = db_dev.state.actual_state[:, :, :UPS]     # pyright: ignore[reportOptionalMemberAccess]
        up = db_dev.params.unit_params[:, :, :UPS]          # pyright: ignore[reportOptionalMemberAccess]

        r = x_final[0] * up[12]
        p = x_final[1]

        gaps = (
            np.abs(p[:, 1:] - p[:, :-1])
            - 1.1 * (r[:, 1:] + r[:, :-1])
        )

        g_check = np.min(gaps, axis=1)

        valid = (
            (flags == SUCCESS)
            | (flags == EVENT_TERMINAL)
        )

        np.testing.assert_allclose(
            events[valid],
            g_check[valid],
            rtol=1e-12,
            atol=1e-14
        )

        print("[CHECK] Event buffer is consistent.")

    # PLOT AND SAVE RESULTS
    if config.plot_results:
        import matplotlib.pyplot as plt
        plot_trajectory(
            db,
            main,
            R0[main],
            LR,
            title=(
                f"CKM1D CPU | {config.scene_id} | "
                f"main_system={main}"
            )
        )

        plt.show()

    if config.save_results:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = (Path(__file__).resolve().parent / "CKM1D_Pointwise")
        out_dir.mkdir(parents=True, exist_ok=True)

        tag = (
            f"{config.scene_id}"
            f"_NS_{NS}"
            f"_BS_{config.cpu_opts.batch_size}"
            f"_NT_{config.cpu_opts.num_threads}"
            f"_NDO_{NDO}"
            f"_{BACKEND.value}_{VARIANT.value}"
            f"_{ts}"
        )

        npz_path = out_dir / f"{tag}.npz"
        meta_path = out_dir / f"{tag}.json"
        csv_path = out_dir / f"{tag}.csv"

        np.savez_compressed(
            npz_path,
            dense_index=db.dense_index,
            dense_time=db.dense_time,
            dense_state=db.dense_state,
            status_flags=model.runtime.device_buffers.status.status_flags,   # pyright: ignore[reportOptionalMemberAccess]
            simulation_time_s=simulation_time,
            device=device
        )

        meta = {
            "config": {
                **asdict(config),
                "backend": BACKEND.value,
                "variant": VARIANT.value,
                "device": device
            },
            "simulation_time_s": simulation_time,
            "time_end": T,
            "scene_parameters": asdict(scene_parameters)
        }

        meta_path.write_text(
            json.dumps(meta, indent=2, default=str),
            encoding="utf-8"
        )

        npts_main = int(db.dense_index[main])

        t = db.dense_time[:npts_main, main]

        R_um = db.dense_state[:npts_main, 0, main, :UPS] * R0[main]
        X_um = db.dense_state[:npts_main, 1, main, :UPS] * LR * 1e6

        main_arr = np.column_stack(
            [t, R_um, X_um]
        )

        header = ",".join(
            ["t_cycles"]
            + [f"R{u}_um" for u in range(UPS)]
            + [f"x{u}_um" for u in range(UPS)]
        )

        np.savetxt(
            csv_path,
            main_arr,
            delimiter=",",
            fmt="%16.12e",
            header=header,
            comments=""
        )

        print(f"Saved: {npz_path}")
        print(f"Saved: {meta_path}")
        print(f"Saved: {csv_path}")
