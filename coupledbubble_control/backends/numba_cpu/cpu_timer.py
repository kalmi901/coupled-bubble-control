import ctypes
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


@nb.njit(inline="always")
def mark(buf, counters, phase, previous):

    now = ticks(buf)

    counters[phase] += now - previous

    return now
