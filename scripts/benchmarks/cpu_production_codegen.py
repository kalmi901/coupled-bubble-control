from __future__ import annotations

import benchmark_bootstrap

import argparse
import csv
import inspect
import re
from pathlib import Path

import numpy as np
import numba as nb

from numba.core.registry import CPUDispatcher

from cpu_batch_prof import ProfilerConfig
from kernel_prof import (
    SCENE_DICT,
    build_parameter_ranges
)

from coupledbubble_control.models import CKM1D
from coupledbubble_control.backends import (
    BackendName,
    KernelVariant,
    CPUOpts
)


# --------------------------------------------------------
# ---------------- MODEL INITIALIZATION ------------------
# --------------------------------------------------------

def build_model(scene_id, variant, lin_solver):

    config = ProfilerConfig(
        scene_id=scene_id,
        num_systems=256,
        seed=11,
        lin_solver=lin_solver,
        variant=variant,
        cpu_opts=CPUOpts(
            batch_size=128,
            num_threads=1,
            parallel=True,
            fastmath=False,
            profile=False
        )
    )

    scene = SCENE_DICT[scene_id]

    R0, X0, PA, FR, PS = build_parameter_ranges(
        config,
        scene
    )

    UPS = len(scene.R0)

    model = CKM1D(
        num_systems=config.num_systems,
        systems_per_block=1,
        units_per_system=UPS,
        num_components=len(scene.PA),
        acoustic_field="SW_A",
        num_stored_points=0,

        R0=R0,
        PA=PA,
        FR=FR,
        PS=PS,
        REF_FREQ=scene.FR[0].values[0],

        backend=BackendName.NUMBA_CPU,
        variant=KernelVariant(variant),
        cpu_opts=config.cpu_opts,
        lin_solver=lin_solver
    )

    hb = model.runtime.host_buffers

    hb.state.time_end[:] = scene.T

    hb.state.actual_state[1, :, :UPS] = X0

    return model


# --------------------------------------------------------
# ---------------- LLVM IR ANALYSIS ----------------------
# --------------------------------------------------------

def extract_native_ir(llvm, symbol):
    """
    Extract only the native function definition,
    excluding CPython wrappers and other linked functions.
    """

    escaped = re.escape(symbol)

    pattern = (
        r'^define\b[^\n]*@'
        rf'(?:"{escaped}"|{escaped})'
        r'\('
    )

    start = re.search(
        pattern,
        llvm,
        flags=re.MULTILINE
    )

    if start is None:
        return None

    body = llvm[start.start():]

    end = re.search(
        r'^}',
        body,
        flags=re.MULTILINE
    )

    if end is None:
        return None

    return body[:end.end()]


def inspect_native_ir(llvm):

    if llvm is None:
        return {
            "fp64_vector_widths": "",
            "vector_fp_ops": "",
            "vector_loops": "",
            "nrt_alloc_sites": ""
        }

    vector_ops = re.findall(
        r"\b(?:fadd|fsub|fmul|fdiv|fneg|frem)\b"
        r"[^\n]*?<(\d+) x double>",
        llvm
    )

    widths = sorted({
        int(w) for w in vector_ops
    })

    vector_loops = re.findall(
        r"^vector\.body\d*:",
        llvm,
        flags=re.MULTILINE
    )

    alloc_sites = re.findall(
        r"\b(?:call|invoke)\b[^\n]*"
        r"@NRT_(?:MemInfo_alloc\w*|Allocate\w*)\(",
        llvm
    )

    return {
        "fp64_vector_widths": ";".join(
            str(w) for w in widths
        ),
        "vector_fp_ops": len(vector_ops),
        "vector_loops": len(vector_loops),
        "nrt_alloc_sites": len(alloc_sites)
    }


# --------------------------------------------------------
# ---------------- DISPATCHER DISCOVERY ------------------
# --------------------------------------------------------

def find_children(dispatcher):

    variables = inspect.getclosurevars(
        dispatcher.py_func
    )

    dependencies = {
        **variables.globals,
        **variables.nonlocals
    }

    for name, value in sorted(dependencies.items()):

        if isinstance(value, CPUDispatcher):
            yield name, value


# --------------------------------------------------------
# ---------------- CODEGEN EXPORT ------------------------
# --------------------------------------------------------

def dump_dispatcher(
        dispatcher,
        path,
        output_dir,
        rows,
        visited
    ):

    if id(dispatcher) in visited:
        return

    visited.add(id(dispatcher))

    short_name = path.rsplit(".", 1)[-1]

    print(f"\n{path}")

    signatures = dispatcher.signatures

    if not signatures:

        print("  No separate compiled signature")

        rows.append({
            "function": path,
            "signature": "",
            "artifact": "",
            "native_lines": "",
            "fp64_vector_widths": "",
            "vector_fp_ops": "",
            "vector_loops": "",
            "nrt_alloc_sites": "",
            "status": "not_separately_compiled"
        })

    for sig in signatures:

        prefix = (
            f"{len(rows):03d}_{short_name}"
        )

        llvm = dispatcher.inspect_llvm(sig)
        asm = dispatcher.inspect_asm(sig)

        symbol = (
            dispatcher.overloads[sig]
            .fndesc.llvm_func_name
        )

        native = extract_native_ir(
            llvm,
            symbol
        )

        # Complete generated LLVM module

        (output_dir / f"{prefix}.ll").write_text(
            llvm,
            encoding="utf-8"
        )

        # Complete generated machine code

        (output_dir / f"{prefix}.asm").write_text(
            asm,
            encoding="utf-8"
        )

        # Native function only

        if native is not None:

            (output_dir / f"{prefix}.native.ll").write_text(
                native,
                encoding="utf-8"
            )

        stats = inspect_native_ir(native)

        row = {
            "function": path,
            "signature": str(sig),
            "artifact": prefix,
            "native_lines": (
                len(native.splitlines())
                if native is not None
                else ""
            ),
            **stats,
            "status": (
                "compiled"
                if native is not None
                else "native_symbol_not_found"
            )
        }

        rows.append(row)

        print(
            "  FP64 vector widths:",
            stats["fp64_vector_widths"]
        )

        print(
            "  Vector FP operations:",
            stats["vector_fp_ops"]
        )

        print(
            "  NRT allocation sites:",
            stats["nrt_alloc_sites"]
        )

    # Recursively inspect nested Numba functions

    for name, child in find_children(dispatcher):

        dump_dispatcher(
            child,
            f"{path}.{name}",
            output_dir,
            rows,
            visited
        )


# --------------------------------------------------------
# ---------------- SINGLE CONFIGURATION ------------------
# --------------------------------------------------------

def run_inspection(scene_id, variant, lin_solver):

    print("\n" + "=" * 70)
    print("Scene:         ", scene_id)
    print("Variant:       ", variant)
    print("Linear solver: ", lin_solver)
    print("=" * 70)

    output_dir = (
        Path("artifacts/production_codegen")
        / scene_id
        / lin_solver
        / variant
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model = build_model(
        scene_id,
        variant,
        lin_solver
    )

    # Compile through the actual production code path.
    # No performance measurement is performed here.

    model.solve(
        max_steps=2,
        sync_from_host=True
    )

    solver = model.runtime.solver

    kernel = solver.keywords["kernel"]  # pyright: ignore[reportOptionalMemberAccess]

    rows = []

    dump_dispatcher(
        kernel,
        "kernel",
        output_dir,
        rows,
        set()
    )

    with (output_dir / "summary.csv").open(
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

    print("\nArtifacts:", output_dir)


# --------------------------------------------------------
# ---------------- MAIN ----------------------------------
# --------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--lin-solver",
        choices=["dense_gauss", "matrix_free"],
        default="dense_gauss"
    )

    args = parser.parse_args()

    print("Numba:", nb.__version__)
    print("NumPy:", np.__version__)

    for scene_id in (
        "2B_TYPICAL",
        "4B_TYPICAL"
    ):

        for variant in (
            "batched",
            "batched_fused"
        ):

            run_inspection(
                scene_id,
                variant,
                args.lin_solver
            )
