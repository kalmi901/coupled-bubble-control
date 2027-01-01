from __future__ import annotations

import dev_bootstap
import tyro
import time
import json
import numpy as np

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

from verify_CKM1D_paramstudy import (
    SCENE_DICT,
    build_parameter_ranges
)

from verify_CKM1D_pointwise_fixed_ups_cpu import (
    get_cpu_name,
    print_status,
    plot_trajectory
)


@dataclass
class Config:
    scene_id: str = "4B_PA1_CASE1"
    num_systems: int = 16
    num_dense_output: int = 4096
    main_system: int = -1
    time_end: Optional[float] = None
    max_steps: int = 1_000_000
    plot_results: bool = True
    save_results: bool = True
    plot_resolution: int = 16
    cpu_opts: CPUOpts = field(default_factory=CPUOpts)
    lin_solver: Literal["dense_lapack", "dense_gauss", "matrix_free"] = "dense_lapack"

    def __post_init__(self):

        if self.num_systems < 1:
            raise ValueError("num_systems must be >= 1")

        if self.num_dense_output < 1:
            raise ValueError("num_dense_output must be >= 1")

        if self.plot_resolution < 1:
            raise ValueError("plot_resolution must be >= 1")

        if not -self.num_systems <= self.main_system < self.num_systems:
            self.main_system = 0


def plot_parameter_study(
        config,
        scene_parameters,
        db,
        R0, X0, PA, FR,
        LR
    ):

    import matplotlib.pyplot as plt

    NS, UPS = R0.shape
    plot_n = min(config.plot_resolution, NS)
    sel = np.linspace(0, NS-1, plot_n, dtype=np.int64)
    cmap = plt.get_cmap("tab10" if UPS <= 10 else "tab20")
    unit_colors = [cmap(u % cmap.N) for u in range(UPS)]

    # --- Parameter sweep axis ---

    idx = scene_parameters.sweep_axis
    sweep_param = scene_parameters.sweep_param

    if sweep_param == "PA":

        y_vals = PA[idx, :]
        y_label = f"PA{idx} [bar]"

    elif sweep_param == "R0":

        y_vals = R0[:, idx]
        y_label = f"R0{idx} [µm]"

    elif sweep_param == "FR":

        y_vals = FR[idx, :]
        y_label = f"FR{idx} [kHz]"

    elif sweep_param == "X0":

        y_vals = X0[:, idx]
        y_label = f"X0{idx} [-]"

    else:
        raise NotImplementedError(sweep_param)

    # --- Initialize figure ---
    x_label = "Acoustic cycles"
    view_elev, view_azim = 25, -60

    fig = plt.figure(figsize=(12, 6))
    axR = fig.add_subplot(1, 3, 1, projection="3d")
    axX = fig.add_subplot(1, 3, 2, projection="3d")
    axD = fig.add_subplot(1, 3, 3, projection="3d")

    # --- Plot selected systems ---
    for sys_id in sel:
        npts = int(db.dense_index[sys_id])
        if npts == 0:
            continue

        t = db.dense_time[:npts, sys_id]
        y = np.full_like(t, y_vals[sys_id])
        R_um = db.dense_state[:npts, 0, sys_id, :UPS] * R0[sys_id]
        X_um = db.dense_state[:npts, 1, sys_id, :UPS] * LR * 1e6

        for u in range(UPS):
            color = unit_colors[u]
            axR.plot(t, y, R_um[:, u], color=color, label = f"Bubble {u}")
            axX.plot(t, y, X_um[:, u], color=color, label = f"Bubble {u}")

            if u < UPS - 1:
                axD.plot(t, y, R_um[:, u+1] + R_um[:, u], color=color, label=f"R{u+1} + R{u}")
                axD.plot(t, y, X_um[:, u+1] - X_um[:, u], color=color, linestyle="--", label=f"x{u+1} - x{u}")

    for ax in (axR, axX, axD):

        ax.set_xlabel("Acoustic cycles")
        ax.set_ylabel(y_label)

        ax.view_init( # type: ignore
            elev=25,
            azim=-60
        )

    axR.set_zlabel("Radius [µm]")       # type: ignore
    axX.set_zlabel("Position [µm]")     # type: ignore
    axD.set_zlabel("Rj+Ri & Dji [µm]")  # type: ignore

    axR.set_title("Radial dynamics")
    axX.set_title("Translational dynamics")
    axD.set_title("Bubble distances")

    fig.suptitle(
        f"CKM1D CPU parameter study | {config.scene_id}"
    )

    fig.tight_layout()

    return fig


if __name__ == "__main__":
    config = tyro.cli(Config)
    if config.scene_id not in SCENE_DICT:
        raise ValueError(
            f"Unknown scene_id: {config.scene_id}\n"
            f"Available scenes: {list(SCENE_DICT)}"
        )

    scene_parameters = SCENE_DICT[config.scene_id]

    BACKEND = BackendName.NUMBA_CPU
    VARIANT = KernelVariant.BATCHED
    NS = config.num_systems
    UPS = len(scene_parameters.R0)
    NK = len(scene_parameters.PA)
    AC = "SW_A"
    NDO = config.num_dense_output

    T = scene_parameters.T if config.time_end is None else config.time_end

    # --- Generate physical parameters ---

    R0, X0, \
    PA, FR, PS = build_parameter_ranges(
        config,
        scene_parameters
    )

    CL = MaterialProperties.CL
    REF_FREQ = scene_parameters.FR[0].values[0]
    LR = CL / (REF_FREQ * 1000)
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

    # UPDATE HOST BUFFERS
    hb = model.runtime.host_buffers
    hb.state.time_end[:] = T
    hb.state.actual_state[1, :, :UPS] = X0

    # RUN SIMULATIONS
    start_time = time.perf_counter()
    model.solve(
        max_steps=config.max_steps,
        sync_from_host=True,
        sync_to_host=True,
        benchmark=True,
        debug=False
    )
    simulation_time = time.perf_counter() - start_time

    print(
        f"\nSimulation time (including JIT): "
        f"{simulation_time:.3f} s"
    )

    print_status(model)

    # --- Dense output checks ---
    main = config.main_system % NS
    db = hb.dense
    # 1) dense_index valdity range
    di = db.dense_index.astype(np.int64)

    assert np.all(di >= 0)
    assert np.all(di <= NDO)

    print("Minimum dense points:", np.min(di))
    print("Maximum dense points:", np.max(di))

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

        plot_parameter_study(
            config,
            scene_parameters,
            db,
            R0, X0, PA, FR,
            LR
        )

        plt.show()

    if config.save_results:
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        out_dir = (Path(__file__).resolve().parent / "CKM1D_ParameterStudy")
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

        np.savez_compressed(
            npz_path,
            dense_index=db.dense_index,
            dense_time=db.dense_time,
            dense_state=db.dense_state,
            status_flags=model.runtime.device_buffers.status.status_flags, # pyright: ignore[reportOptionalMemberAccess]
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

        print(f"Saved: {npz_path}")
        print(f"Saved: {meta_path}")
