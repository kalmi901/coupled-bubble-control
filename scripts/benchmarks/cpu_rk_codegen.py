from __future__ import annotations

import benchmark_bootstrap

from pathlib import Path
import re

import numpy as np
import numba as nb

from coupledbubble_control.backends.numba_cpu.rkck45_stages import (
    make_stage_op,
    make_finalize
)

from coupledbubble_control.backends.common.rkck45_coefficients import (
    B31, B61, C, CE
)


def dump_codegen(name, func, output_dir):

    signature = func.signatures[0]

    llvm = func.inspect_llvm(signature)
    asm = func.inspect_asm(signature)

    (output_dir / f"{name}.ll").write_text(
        llvm,
        encoding="utf-8"
    )

    (output_dir / f"{name}.asm").write_text(
        asm,
        encoding="utf-8"
    )

    # LLVM vector widths
    widths = sorted({
        int(w)
        for w in re.findall(
            r"<(\d+) x double>",
            llvm
        )
    })

    # Static packed floating point arithmetic instructions
    packed = re.findall(
        r"\b(?:v?addpd|v?subpd|v?mulpd|v?divpd)\b",
        asm
    )

    print(f"\n{name}")
    print(f"  Signature:             {signature}")
    print(f"  LLVM FP64 widths:      {widths}")
    print(f"  Packed FP instructions: {len(packed)}")


def inspect_stages(UPS, B=128):

    SD = 4

    output_dir = Path(
        f"artifacts/rk_codegen/ups_{UPS}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    shape = (SD, UPS, B)

    x = rng.random(shape)
    h = rng.random(B)

    k = tuple(
        rng.random(shape)
        for _ in range(6)
    )

    out = np.empty_like(x)
    error = np.empty_like(x)

    stage3 = make_stage_op(SD, UPS, B31)
    stage6 = make_stage_op(SD, UPS, B61)
    finalize = make_finalize(SD, UPS, C, CE)

    # JIT compilation
    stage3(out, x, h, *k[:5])
    stage6(out, x, h, *k[:5])
    finalize(out, error, x, h, *k)

    print(f"\n--- UPS={UPS}, B={B} ---")

    dump_codegen("stage3", stage3, output_dir)
    dump_codegen("stage6", stage6, output_dir)
    dump_codegen("finalize", finalize, output_dir)


if __name__ == "__main__":

    print(f"Numba: {nb.__version__}")
    print(f"NumPy: {np.__version__}")

    inspect_stages(UPS=2)
    inspect_stages(UPS=4)
