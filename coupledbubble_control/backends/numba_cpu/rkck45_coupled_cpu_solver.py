from __future__ import annotations

import numpy as np
import numba as nb
import time

from ..cpu_opts import CPUOpts

from ..common.solver_status import (
    SUCCESS,
    EVENT_TERMINAL,
    MAX_STEPS_REACHED,
    STEP_SIZE_LIMIT,
    SINGULARITY_OR_NAN
)


def solver(
        kernel,
        d_buffers,
        model_spec,
        execution_spec,
        solver_spec,
        max_steps: int,
        kernel_steps: int = 2048,
        benchmark: bool = False,
        debug: bool = False,
        cpu_opts: CPUOpts | None = None
    ):

    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")

    batch_size = (
        cpu_opts.batch_size
        if cpu_opts is not None
        else 32
    )

    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    # Save current Numba thread configuration
    previous_num_threads = nb.get_num_threads()

    if cpu_opts is not None:

        if cpu_opts.num_threads is not None:
            nb.set_num_threads(cpu_opts.num_threads)

    try:

        if debug:
            print("NUMBA.CPU kernel")
            print( "Num threads:", nb.get_num_threads())
            print( "Num systems:", execution_spec.ns)
            if cpu_opts is not None:

                batch_size = cpu_opts.batch_size

                num_batches = (
                    execution_spec.ns
                    + batch_size - 1
                ) // batch_size

                print("Batch size:", batch_size)
                print("Num batches:", num_batches)

        # ----------------------------------------------------
        # ---------------- KERNEL EXECUTION ------------------
        # ----------------------------------------------------

        t0 = time.perf_counter()

        kernel(
            max_steps,
            batch_size,
            # State
            d_buffers.state.actual_time,
            d_buffers.state.time_end,
            d_buffers.state.time_begin,
            d_buffers.state.time_step,
            d_buffers.state.actual_state,
            # Parameters
            d_buffers.params.unit_params,
            d_buffers.params.system_params,
            d_buffers.params.control_params,
            d_buffers.params.coupling_matrices,
            # Dense output
            d_buffers.dense.dense_index,
            d_buffers.dense.dense_time,
            d_buffers.dense.dense_state,
            # Status
            d_buffers.status.actual_event,
            d_buffers.status.status_flags,
            d_buffers.status.total_steps,
            d_buffers.status.rejected_steps
        )

        t1 = time.perf_counter()

        # ----------------------------------------------------
        # ---------------- DEBUG INFORMATION -----------------
        # ----------------------------------------------------

        if debug:
            flags = d_buffers.status.status_flags
            print("Execution time:", t1 - t0)
            print("Successful systems:", np.sum(flags == SUCCESS))
            print("Maximum steps reached:", np.sum(flags == MAX_STEPS_REACHED))
            print( "Step size limit:", np.sum(flags == STEP_SIZE_LIMIT))
            print("Singularity / NaN:", np.sum(flags == SINGULARITY_OR_NAN))
            print("Total steps:", np.sum(d_buffers.status.total_steps))
            print("Rejected steps:", np.sum(d_buffers.status.rejected_steps))
            print("Mean steps per system:", np.mean(d_buffers.status.total_steps))
            print("Maximum steps per system:", np.max(d_buffers.status.total_steps))
            print("Event terminated systems:", np.sum(flags == EVENT_TERMINAL))

        # Match CUDA backend return format
        if benchmark:
            return [t1 - t0]

        return None

    finally:

        # Restore previous thread configuration
        if cpu_opts is not None:

            if cpu_opts.num_threads is not None:

                nb.set_num_threads(previous_num_threads)
