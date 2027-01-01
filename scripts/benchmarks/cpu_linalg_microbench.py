from __future__ import annotations

import benchmark_bootstrap

import argparse
import time
import numpy as np
import numba as nb

from pprint import pprint
from scipy.linalg import lapack
from threadpoolctl import threadpool_info, threadpool_limits

from coupledbubble_control.backends.numba_cpu.linalg.lapack import solve_inplace as lapack_solve
from coupledbubble_control.backends.numba_cpu.linalg.gauss_elimination import solve_inplace as gauss_solve

# --------------------------------------------------------
# ---------------- BASELINE ------------------------------
# --------------------------------------------------------

@nb.njit
def copy_only(A, b):
    pass


# --------------------------------------------------------
# ---------------- BENCHMARK RUNNER ----------------------
# --------------------------------------------------------

def make_runner(solve):

    @nb.njit
    def run(As, bs, A, b, out, repeats):

        NS, M = bs.shape

        for rep in range(repeats):

            for e in range(NS):

                # Restore original linear system
                for i in range(M):

                    b[i] = bs[e, i]

                    for j in range(M):
                        A[i, j] = As[e, i, j]

                # Selected linear solver
                solve(A, b)

                # Store result
                for i in range(M):
                    out[e, i] = b[i]

    return run


# --------------------------------------------------------
# ---------------- TEST DATA -----------------------------
# --------------------------------------------------------

def make_inputs(M, NS, seed=42):

    rng = np.random.default_rng(seed)

    As = rng.normal(size=(NS, M, M))

    idx = np.arange(M)

    # Disable diagonal coupling
    As[:, idx, idx] = 0.0

    # Disable same-bubble cross-coupling
    if M % 2 == 0:

        UPS = M // 2
        u = np.arange(UPS)

        As[:, u, UPS + u] = 0.0
        As[:, UPS + u, u] = 0.0

    # Generate nonsymmetric, diagonally dominant systems
    row_sum = np.sum(np.abs(As), axis=2)
    scale = np.maximum(np.max(row_sum, axis=1), 1.0)

    As *= 0.4 / scale[:, None, None]

    # Identity + coupling matrix
    As[:, idx, idx] = 1.0

    bs = rng.normal(size=(NS, M))

    return (
        np.ascontiguousarray(As),
        np.ascontiguousarray(bs)
    )


def make_buffers(M, NS):

    A = np.empty((M, M), dtype=np.float64)
    b = np.empty(M, dtype=np.float64)
    out = np.empty((NS, M), dtype=np.float64)

    return A, b, out


# --------------------------------------------------------
# ---------------- LAPACK INITIALIZATION ----------------
# --------------------------------------------------------

def load_blas():

    # Force SciPy's LAPACK path to initialize.
    lapack.dgesv( # pyright: ignore[reportAttributeAccessIssue]
        np.eye(2, dtype=np.float64),
        np.ones(2, dtype=np.float64)
    )


# --------------------------------------------------------
# ---------------- NUMERICAL CHECK -----------------------
# --------------------------------------------------------

def verify_pivoting(solve, M):

    As, bs = make_inputs(M, 1)

    A = As[0].copy()
    b = bs[0].copy()

    # Force a row permutation in the factorization
    A[[0, 1]] = A[[1, 0]]

    reference = np.linalg.solve(A, b)

    solve(A, b)

    np.testing.assert_allclose(
        b,
        reference,
        rtol=1e-11,
        atol=1e-12
    )


# --------------------------------------------------------
# ---------------- BENCHMARK -----------------------------
# --------------------------------------------------------

def benchmark_size(M, NS, repeats, samples):

    As, bs = make_inputs(M, NS)

    reference = np.linalg.solve(
        As, bs[..., None]
    )[..., 0]

    methods = {
        "copy_only": copy_only,
        "gauss": gauss_solve,
        "lapack": lapack_solve,
    }

    runners = {}
    buffers = {}
    timings = {}

    # Warm-up and numerical validation
    for name, solve in methods.items():

        run = make_runner(solve)

        A, b, out = make_buffers(M, NS)

        # JIT compilation excluded from measurements
        run(As, bs, A, b, out, 1)

        if name != "copy_only":

            np.testing.assert_allclose(
                out,
                reference,
                rtol=1e-11,
                atol=1e-12
            )

            verify_pivoting(solve, M)

        else:

            np.testing.assert_array_equal(out, bs)

        runners[name] = run
        buffers[name] = (A, b, out)
        timings[name] = []

    # Rotate execution order between samples
    names = list(methods.keys())

    for sample in range(samples):

        order = (
            names[sample % len(names):]
            + names[:sample % len(names)]
        )

        for name in order:

            A, b, out = buffers[name]

            t0 = time.perf_counter_ns()

            runners[name](
                As, bs, A, b, out, repeats
            )

            t1 = time.perf_counter_ns()

            timings[name].append(
                (t1 - t0) / (NS * repeats)
            )

    # Print summary
    median = {}

    print(f"\nMatrix size: {M} x {M}")
    print(f"Systems per sample: {NS * repeats:,}")

    print(
        f"{'Method':>12}"
        f"{'Median [ns]':>15}"
        f"{'Min [ns]':>15}"
        f"{'Max residual':>18}"
    )

    for name in names:

        values = np.asarray(timings[name])
        median[name] = np.median(values)

        if name == "copy_only":

            residual = "-"

        else:

            out = buffers[name][2]

            np.testing.assert_allclose(
                out,
                reference,
                rtol=1e-11,
                atol=1e-12
            )

            r = (
                np.einsum("nij,nj->ni", As, out)
                - bs
            )

            residual = f"{np.max(np.abs(r)):.3e}"

        print(
            f"{name:>12}"
            f"{median[name]:15.2f}"
            f"{np.min(values):15.2f}"
            f"{residual:>18}"
        )

    print(
        "Gauss speedup vs. LAPACK: "
        f"{median['lapack'] / median['gauss']:.3f}x"
    )

    return median


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[4, 6, 8, 16, 32, 64]
    )

    parser.add_argument(
        "--num-systems", type=int, default=256
    )

    parser.add_argument(
        "--repeats", type=int, default=32
    )

    parser.add_argument(
        "--samples", type=int, default=5
    )

    args = parser.parse_args()

    if nb.config.NRT_STATS: # pyright: ignore[reportAttributeAccessIssue]
        raise RuntimeError(
            "Disable NUMBA_NRT_STATS for timing benchmarks"
        )

    if (
        min(args.sizes) < 1
        or args.num_systems < 1
        or args.repeats < 1
        or args.samples < 1
    ):
        raise ValueError("Invalid benchmark configuration")

    load_blas()

    with threadpool_limits(limits=1, user_api="blas"):

        print("Numba:", nb.__version__)
        print("NumPy:", np.__version__)

        print("\n--- Loaded BLAS libraries ---")
        pprint(threadpool_info())

        results = {}

        for M in args.sizes:
            results[M] = benchmark_size(
                M,
                args.num_systems,
                args.repeats,
                args.samples
            )

        print("\n--- Final summary [ns/system] ---")

        print(
            f"{'M':>5}"
            f"{'Copy':>12}"
            f"{'Gauss':>12}"
            f"{'LAPACK':>12}"
            f"{'Speedup':>12}"
        )

        for M, row in results.items():
            print(
                f"{M:5d}"
                f"{row['copy_only']:12.2f}"
                f"{row['gauss']:12.2f}"
                f"{row['lapack']:12.2f}"
                f"{row['lapack']/row['gauss']:12.3f}"
            )


if __name__ == "__main__":
    main()