from __future__ import annotations

from typing import Any

import numpy as np
import torch


def create_view(
        d_ary: Any,
        name: str,
        *,
        hard_fail: bool = True
    ) -> torch.Tensor:

    """
    Create a zero-copy PyTorch view over a solver buffer.

    Supported backends:
        - NumPy (Numba CPU)
        - Numba CUDA
        - CuPy
    """

    if isinstance(d_ary, np.ndarray):

        if not d_ary.flags.writeable:
            raise ValueError(f"[{name}] Read-only NumPy array")

        out = torch.from_numpy(d_ary)
        backend = "numba_cpu"
        expected_device = "cpu"

    elif hasattr(d_ary, "device_ctypes_pointer"):

        out = torch.as_tensor(d_ary, device="cuda")
        backend = "numba"
        expected_device = "cuda"

    elif (
        hasattr(d_ary, "__cuda_array_interface__")
        and hasattr(d_ary, "__dlpack__")
    ):

        out = torch.from_dlpack(d_ary)
        backend = "cupy"
        expected_device = "cuda"

    else:
        raise TypeError(
            f"[{name}] Unsupported array type: {type(d_ary)}"
        )

    if out.device.type != expected_device:
        raise RuntimeError(
            f"[{name}] Expected {expected_device}, "
            f"got {out.device}"
        )

    assert_zero_copy(
        d_ary,
        out,
        name,
        backend=backend,
        hard_fail=hard_fail
    )

    return out


def assert_zero_copy(
        d_ary: Any,
        torch_tensor: torch.Tensor,
        name: str,
        *,
        backend: str | None = None,
        hard_fail: bool = False
    ) -> None:

    if torch_tensor.numel() == 0:
        return

    ptr_torch = torch_tensor.data_ptr()

    if isinstance(d_ary, np.ndarray):
        ptr_backend = d_ary.__array_interface__["data"][0]
        backend = backend or "numba_cpu"

    elif hasattr(d_ary, "device_ctypes_pointer"):
        ptr_backend = d_ary.device_ctypes_pointer.value
        backend = backend or "numba"

    elif hasattr(d_ary, "__cuda_array_interface__"):
        ptr_backend = d_ary.__cuda_array_interface__["data"][0]
        backend = backend or "cupy"

    else:
        raise TypeError(
            f"[{name}] Unknown backend type: {type(d_ary)}"
        )

    if ptr_backend != ptr_torch:

        msg = (
            f"[Interop WARNING] {name} is NOT zero-copy!\n"
            f"  backend: {backend}\n"
            f"  backend ptr: {ptr_backend}\n"
            f"  torch ptr: {ptr_torch}\n"
            f"  shape: {tuple(torch_tensor.shape)}\n"
            f"  device: {torch_tensor.device}"
        )

        if hard_fail:
            raise RuntimeError(msg)

        print(msg)

    else:
        print(
            f"[Interop OK] {name} zero-copy ({backend}) | "
            f"shape={tuple(torch_tensor.shape)} "
            f"dtype={torch_tensor.dtype}"
        )
