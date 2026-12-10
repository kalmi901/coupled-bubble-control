from __future__ import annotations
import dev_bootstap
from coupledbubble_control.models import CKM1D
import numpy as np
import matplotlib.pyplot as plt

from coupledbubble_control.models import MaterialProperties
from coupledbubble_control.backends import BackendName, KernelVariant
P0 = MaterialProperties.P0


if __name__ == "__main__":

    NS = 1024
    UPS = 2
    NK = 1
    AC = "SW_N"
    NDO = 0
    BACKEND = BackendName.NUMBA_CPU
    VARIANT = KernelVariant.BATCHED

    R0 = np.repeat(
        np.linspace(10, 100, NS, endpoint=True, dtype=np.float64),
        UPS).reshape(NS, UPS)

    print(R0)

    # Shapes (K, NUM_ENVS)
    PA = np.stack([
        np.full((NS,), 0.20, dtype=np.float64),
        #np.full((NS,), 0.0, dtype=np.float64)
    ], axis=0)

    FR = np.stack([
        np.full((NS,), 20.0, dtype=np.float64),
        #np.full((NS,), 40.0, dtype=np.float64)
    ], axis=0)

    PS = np.zeros((NK, NS), dtype=np.float64)
    LR   = 1500 / (20 * 1000)      # Reference Lenght (m)

    print("PA", PA)
    print("FREQ", FR)
    input()

    model = CKM1D(
        num_systems = NS,
        systems_per_block = 1,
        units_per_system = UPS,
        num_components = NK,
        acoustic_field = AC,
        num_stored_points = NDO,
        R0 = R0,
        PA = PA,
        FR = FR,
        PS = PS,
        REF_FREQ = 20.0,
        backend = BACKEND,
        variant = VARIANT
    )

    model.runtime.host_buffers.state.time_end[:] = 0.1
    model.runtime.host_buffers.state.actual_state[1, :, 0] = -0.1
    model.runtime.host_buffers.state.actual_state[1, :, 1] =  0.1

    print("WARM-UP / JIT COMPILATION")

    kernel_times = model.solve(
        benchmark=True,
        debug=True,
        sync_from_host=True
    )

    print(kernel_times)

    print("BENCHMARK")

    for i in range(10):

        kernel_times = model.solve(
            benchmark=True,
            debug=False,
            sync_from_host=True
        )

        print(f"Run {i+1:02d}: {kernel_times[0]*1000:.3f} ms")