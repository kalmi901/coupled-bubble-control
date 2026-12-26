import ctypes
import time

import numpy as np
import numba as nb


kernel32 = ctypes.WinDLL("kernel32")

_qpc = kernel32.QueryPerformanceCounter
_qpc.argtypes = [ctypes.c_void_p]
_qpc.restype = ctypes.c_int32

_qpf = kernel32.QueryPerformanceFrequency
_qpf.argtypes = [ctypes.c_void_p]
_qpf.restype = ctypes.c_int32


freq = ctypes.c_int64()

if not _qpf(ctypes.byref(freq)):
    raise RuntimeError("QPF failed")

QPC_FREQ = freq.value


@nb.njit(inline="always")
def ticks(buf):
    _qpc(buf.ctypes)
    return buf[0]


@nb.njit
def timer_test(n):
    buf = np.empty(1, dtype=np.int64)

    start = ticks(buf)

    for i in range(n):
        ticks(buf)

    end = ticks(buf)

    return end - start


if __name__ == "__main__":

    n = 1_000_000

    # JIT warmup
    timer_test(10)

    print("QPC frequency:", QPC_FREQ, "Hz")

    for i in range(5):

        t0 = time.perf_counter()
        elapsed_ticks = timer_test(n)
        wall = time.perf_counter() - t0

        elapsed = elapsed_ticks / QPC_FREQ

        print(
            f"QPC: {elapsed:.6f} s | "
            f"Wall: {wall:.6f} s | "
            f"Timer cost: {elapsed / n * 1e9:.2f} ns"
        )
