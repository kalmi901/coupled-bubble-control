from __future__ import annotations

import benchmark_bootstrap

import argparse
import re
import time

import numpy as np
import numba as nb

from pathlib import Path

from coupledbubble_control.backends.common.rkck45_coefficients import B31

b31, b32 = B31


# --------------------------------------------------------
# ---------------- RK STAGE IMPLEMENTATIONS --------------
# --------------------------------------------------------

def make_stages(fastmath=False):

    @nb.njit(fastmath=fastmath)
    def stage_numpy(out, x, h, k1, k2):

        out[:] = x + h * (
            b31 * k1 + b32 * k2
        )


    @nb.njit(fastmath=fastmath)
    def stage_loop(out, x, h, k1, k2):

        UPS = x.shape[1]
        B = x.shape[2]

        for s in range(4):

            for u in range(UPS):

                for e in range(B):

                    out[s, u, e] = (
                        x[s, u, e]
                        + h[e] * (
                            b31 * k1[s, u, e]
                            + b32 * k2[s, u, e]
                        )
                    )


    @nb.njit(fastmath=fastmath)
    def stage_unrolled(out, x, h, k1, k2):

        UPS = x.shape[1]
        B = x.shape[2]

        for s in nb.literal_unroll((0, 1, 2, 3)):

            for u in range(UPS):

                for e in range(B):

                    out[s, u, e] = (
                        x[s, u, e]
                        + h[e] * (
                            b31 * k1[s, u, e]
                            + b32 * k2[s, u, e]
                        )
                    )

    return {
        "numpy": stage_numpy,
        "loop": stage_loop,
        "unrolled": stage_unrolled,
    }


# --------------------------------------------------------
# ---------------- BENCHMARK RUNNER ----------------------
# --------------------------------------------------------

def make_runner(stage):

    @nb.njit
    def run(x, out, h, k1, k2, repeats):

        for rep in range(repeats):

            stage(out, x, h, k1, k2)

            # Ping-pong buffers.
            # The next stage depends on the previous result.
            x, out = out, x

        return x[0, 0, 0]

    return run


# --------------------------------------------------------
# ---------------- TEST DATA -----------------------------
# --------------------------------------------------------

def make_inputs(UPS, B, seed=42):

    rng = np.random.default_rng(seed)

    shape = (4, UPS, B)

    x = rng.normal(size=shape)
    k1 = rng.normal(size=shape)
    k2 = rng.normal(size=shape)

    h = rng.uniform(
        1e-5, 1e-4, size=B
    )

    return x, h, k1, k2


# --------------------------------------------------------
# ---------------- COMPILER INSPECTION -------------------
# --------------------------------------------------------

def dump_compiler_output(
        name,
        stage,
        runner,
        out_dir
    ):

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    stage_sig = stage.signatures[0]
    runner_sig = runner.signatures[0]

    llvm = stage.inspect_llvm(stage_sig)
    asm = stage.inspect_asm(stage_sig)

    (out_dir / f"{name}_stage.ll").write_text(
        llvm,
        encoding="utf-8"
    )

    (out_dir / f"{name}_stage.asm").write_text(
        asm,
        encoding="utf-8"
    )

    (out_dir / f"{name}_runner.ll").write_text(
        runner.inspect_llvm(runner_sig),
        encoding="utf-8"
    )

    (out_dir / f"{name}_runner.asm").write_text(
        runner.inspect_asm(runner_sig),
        encoding="utf-8"
    )

    # Static packed FP64 instruction count.
    packed_pattern = (
        r"\b(?:v?(?:add|sub|mul|div)pd"
        r"|vfmadd\d*pd|vfmsub\d*pd)\b"
    )

    packed_lines = [
        line for line in asm.splitlines()
        if re.search(packed_pattern, line)
    ]

    ymm_lines = [
        line for line in packed_lines
        if re.search(r"\bymm\d+\b", line)
    ]

    zmm_lines = [
        line for line in packed_lines
        if re.search(r"\bzmm\d+\b", line)
    ]

    alloc_calls = re.findall(
        r"\bcall\b[^\n]*@NRT_MemInfo_alloc",
        llvm
    )

    print(f"\n--- Compiler inspection: {name} ---")

    print(
        "Static packed FP64 instructions:",
        len(packed_lines)
    )

    print(
        "Packed FP64 using YMM:",
        len(ymm_lines)
    )

    print(
        "Packed FP64 using ZMM:",
        len(zmm_lines)
    )

    print(
        "LLVM vector.body present:",
        "vector.body" in llvm
    )

    print(
        "LLVM NRT allocation call sites:",
        len(alloc_calls)
    )

    print(
        "LLVM loop-unroll metadata present:",
        "llvm.loop.unroll" in llvm
    )

    print("Output directory:", out_dir)


# --------------------------------------------------------
# ---------------- BENCHMARK -----------------------------
# --------------------------------------------------------

def benchmark_size(
        UPS,
        B,
        stages,
        repeats,
        samples
    ):

    x0, h, k1, k2 = make_inputs(UPS, B)

    reference = x0 + h * (
        b31 * k1 + b32 * k2
    )

    runners = {}
    medians = {}

    print(f"\nUPS={UPS}, B={B}")

    print(
        f"{'Method':>12}"
        f"{'ns/stage':>16}"
        f"{'ns/element':>16}"
        f"{'Melem/s':>16}"
    )

    for name, stage in stages.items():

        out = np.empty_like(x0)

        # Compile and verify a single stage
        stage(out, x0, h, k1, k2)

        np.testing.assert_allclose(
            out,
            reference,
            rtol=1e-12,
            atol=1e-13
        )

        run = make_runner(stage)

        # Compile the repeated-stage runner
        run(
            x0.copy(),
            np.empty_like(x0),
            h, k1, k2,
            1
        )

        timings = []

        for sample in range(samples):

            x = x0.copy()
            out = np.empty_like(x)

            t0 = time.perf_counter_ns()

            checksum = run(
                x, out,
                h, k1, k2,
                repeats
            )

            t1 = time.perf_counter_ns()

            timings.append(
                (t1 - t0) / repeats
            )

            if not np.isfinite(checksum):
                raise RuntimeError(
                    "Non-finite benchmark result"
                )

            # Recover final ping-pong buffer
            final = x if repeats % 2 == 0 else out

            expected = x0 + repeats * (
                h * (b31*k1 + b32*k2)
            )

            np.testing.assert_allclose(
                final,
                expected,
                rtol=1e-9,
                atol=1e-9
            )

        ns_stage = np.median(timings)

        num_elements = x0.size

        ns_element = ns_stage / num_elements

        melem_per_sec = (
            num_elements * 1e3 / ns_stage
        )

        print(
            f"{name:>12}"
            f"{ns_stage:16.2f}"
            f"{ns_element:16.4f}"
            f"{melem_per_sec:16.2f}"
        )

        runners[name] = run
        medians[name] = ns_stage

    print(
        "Loop speedup:     "
        f"{medians['numpy']/medians['loop']:.3f}x"
    )

    print(
        "Unrolled speedup: "
        f"{medians['numpy']/medians['unrolled']:.3f}x"
    )

    return runners, medians


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--ups", type=int, default=2)
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[1, 8, 32, 128, 256, 512, 1024]
    )
    parser.add_argument("--repeats", type=int, default=10_000)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--fastmath", action="store_true")

    args = parser.parse_args()

    if nb.config.NRT_STATS: # pyright: ignore[reportAttributeAccessIssue]
        raise RuntimeError(
            "Disable NUMBA_NRT_STATS for timing benchmarks"
        )

    if (
        args.ups < 1
        or min(args.batch_sizes) < 1
        or args.repeats < 1
        or args.samples < 1
    ):
        raise ValueError("Invalid benchmark configuration")

    stages = make_stages(
        fastmath=args.fastmath
    )

    print("Numba:", nb.__version__)
    print("Fastmath:", args.fastmath)

    for B in args.batch_sizes:

        runners, medians = benchmark_size(
            args.ups,
            B,
            stages,
            args.repeats,
            args.samples
        )

    # B is a runtime dimension. The compiled signatures
    # are shared by all tested batch sizes.
    out_dir = (
        Path(__file__).resolve().parent
        / "cpu_microbench_artifacts"
        / f"UPS{args.ups}_FM{int(args.fastmath)}"
    )

    for name, stage in stages.items():

        dump_compiler_output(
            name,
            stage,
            runners[name],
            out_dir
        )


if __name__ == "__main__":
    main()