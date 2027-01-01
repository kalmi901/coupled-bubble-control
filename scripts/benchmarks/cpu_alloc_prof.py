from __future__ import annotations

import os

# Must be set before importing Numba
os.environ["NUMBA_NRT_STATS"] = "1"

import benchmark_bootstrap

import argparse
import numpy as np
import numba as nb

from numba.core.runtime import rtsys

from threadpoolctl import threadpool_limits

from cpu_linalg_microbench import (
    copy_only,
    gauss_solve,
    lapack_solve,
    make_runner as make_linalg_runner,
    make_inputs as make_linalg_inputs,
    make_buffers,
    load_blas
)

from cpu_rk_stage_microbench import (
    make_stages,
    make_runner as make_stage_runner,
    make_inputs as make_stage_inputs
)


# --------------------------------------------------------
# ---------------- NRT COUNTERS --------------------------
# --------------------------------------------------------

def measure_allocations(run, args, repeats):

    # All arguments must be prepared before taking
    # the initial snapshot.

    before = rtsys.get_allocation_stats()

    run(*args, repeats)

    after = rtsys.get_allocation_stats()

    return {
        "alloc": after.alloc - before.alloc,
        "free": after.free - before.free,
        "mi_alloc": after.mi_alloc - before.mi_alloc,
        "mi_free": after.mi_free - before.mi_free,
    }


def print_result(name, raw, overhead, count):

    alloc = raw["alloc"] - overhead["alloc"]

    mi_alloc = (
        raw["mi_alloc"]
        - overhead["mi_alloc"]
    )

    print(
        f"{name:>12}"
        f"{raw['alloc']:14d}"
        f"{raw['free']:14d}"
        f"{alloc/count:16.4f}"
        f"{mi_alloc/count:16.4f}"
    )

    if raw["alloc"] != raw["free"]:

        print(
            "  [NOTE] Allocation/free counts differ:",
            raw["alloc"] - raw["free"]
        )


def print_header():

    print(
        f"{'Method':>12}"
        f"{'Raw alloc':>14}"
        f"{'Raw free':>14}"
        f"{'Alloc/call':>16}"
        f"{'MI alloc/call':>16}"
    )


# --------------------------------------------------------
# ---------------- LINEAR SOLVER ALLOCATIONS -------------
# --------------------------------------------------------

def profile_linalg(M, NS, repeats):

    As, bs = make_linalg_inputs(M, NS)

    methods = {
        "copy_only": copy_only,
        "gauss": gauss_solve,
        "lapack": lapack_solve,
    }

    count = NS * repeats

    print(f"\n--- Linalg: M={M}, calls={count:,} ---")

    print_header()

    for name, solve in methods.items():

        run = make_linalg_runner(solve)

        A, b, out = make_buffers(M, NS)

        args = (As, bs, A, b, out)

        # Compile before measuring
        run(*args, 1)

        # Measure fixed Numba call overhead.
        # No linear systems are solved.
        overhead = measure_allocations(
            run, args, 0
        )

        # Actual profiling run
        raw = measure_allocations(
            run, args, repeats
        )

        print_result(
            name,
            raw,
            overhead,
            count
        )


# --------------------------------------------------------
# ---------------- RK STAGE ALLOCATIONS ------------------
# --------------------------------------------------------

def profile_rk_stage(UPS, B, repeats):

    stages = make_stages(fastmath=False)

    x0, h, k1, k2 = make_stage_inputs(UPS, B)

    print(
        f"\n--- RK stage: UPS={UPS}, B={B}, "
        f"calls={repeats:,} ---"
    )

    print_header()

    for name, stage in stages.items():

        run = make_stage_runner(stage)

        x = x0.copy()
        out = np.empty_like(x)

        args = (x, out, h, k1, k2)

        # Compile before measuring
        run(*args, 1)

        x[:] = x0

        overhead = measure_allocations(
            run, args, 0
        )

        raw = measure_allocations(
            run, args, repeats
        )

        print_result(
            name,
            raw,
            overhead,
            repeats
        )


# --------------------------------------------------------
# ---------------- MAIN ----------------------------------
# --------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["all", "linalg", "rk"],
        default="all"
    )

    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[4, 8, 16, 32, 64]
    )

    parser.add_argument("--num-systems", type=int, default=128)
    parser.add_argument("--linalg-repeats", type=int, default=16)
    parser.add_argument("--ups", type=int, default=2)

    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[1, 32, 128, 512]
    )

    parser.add_argument(
        "--stage-repeats",
        type=int,
        default=1000
    )

    args = parser.parse_args()

    if not nb.config.NRT_STATS: # pyright: ignore[reportAttributeAccessIssue]
        raise RuntimeError(
            "Numba NRT statistics are not enabled"
        )

    if (
        min(args.sizes) < 1
        or min(args.batch_sizes) < 1
        or args.num_systems < 1
        or args.linalg_repeats < 1
        or args.ups < 1
        or args.stage_repeats < 1
    ):
        raise ValueError("Invalid profiling configuration")

    print("Numba:", nb.__version__)
    print("NRT stats enabled:", nb.config.NRT_STATS) # pyright: ignore[reportAttributeAccessIssue]

    if args.mode in ("all", "linalg"):

        load_blas()

        with threadpool_limits(
            limits=1,
            user_api="blas"
        ):

            for M in args.sizes:

                profile_linalg(
                    M,
                    args.num_systems,
                    args.linalg_repeats
                )

    if args.mode in ("all", "rk"):

        for B in args.batch_sizes:

            profile_rk_stage(
                args.ups,
                B,
                args.stage_repeats
            )


if __name__ == "__main__":
    main()