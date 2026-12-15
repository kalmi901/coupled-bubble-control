from __future__ import annotations

import numpy as np
import numba as nb

from ..cpu_opts import CPUOpts

from ..common.rkck45_coefficients import (
    A, B21, B31, B41, B51, B61, C, CE
)

from ..common.solver_status import (
    ACTIVE,
    SUCCESS,
    MAX_STEPS_REACHED,
    STEP_SIZE_LIMIT,
    SINGULARITY_OR_NAN
)


def make_kernel(
        ode_fun,
        make_workspace,
        model_spec,
        execution_spec,
        solver_spec,
        cpu_opts: CPUOpts
    ):

    # --- Model Configuration ---
    SD = model_spec.sd

    # --- Execution Configuration ---
    UPS = execution_spec.ups
    NDO = execution_spec.ndo

    # --- Solver Configuration ---
    MIN_STEP = solver_spec.min_step
    MAX_STEP = solver_spec.max_step

    ATOL = solver_spec.atol
    RTOL = solver_spec.rtol

    # --- Cash-Karp Coefficients ---
    a2, a3, a4, a5, a6 = A

    b21 = B21
    b31, b32 = B31
    b41, b42, b43 = B41
    b51, b52, b53, b54 = B51
    b61, b62, b63, b64, b65 = B61

    c1, c2, c3, c4, c5, c6 = C
    ce1, ce2, ce3, ce4, ce5, ce6 = CE

    # --------------------------------------------------------
    # ---------------- BATCH INTEGRATOR ----------------------
    # --------------------------------------------------------

    @nb.njit
    def integrate_batch(
            lo, hi,
            max_steps,
            # State
            g_actual_time,
            g_time_end,
            g_time_begin,
            g_time_step,
            g_actual_state,
            # Parameters
            g_unit_params,
            g_system_params,
            g_control_params,
            g_coupling_matrices,
            # Dense output
            g_dense_index,
            g_dense_time,
            g_dense_state,
            # Status
            g_status_flags,
            g_total_steps,
            g_rejected_steps
        ):

        B = hi - lo

        # ----------------------------------------------------
        # ---------------- LOAD BATCH DATA -------------------
        # ----------------------------------------------------

        # Global layout: (SD, NS, TILE)
        # Local layout:  (SD, UPS, B)

        x = g_actual_state[
            :, lo:hi, :UPS
        ].transpose(0, 2, 1).copy()

        up = g_unit_params[
            :, lo:hi, :UPS
        ].transpose(0, 2, 1).copy()

        sp = g_system_params[:, lo:hi].copy()
        cp = g_control_params[:, lo:hi].copy()

        # Global layout:
        # (NCM, source, NS, target)
        #
        # Local layout:
        # (NCM, target, source, B)

        cm = g_coupling_matrices[
            :, :UPS, lo:hi, :UPS
        ].transpose(0, 3, 1, 2).copy()

        t = g_actual_time[lo:hi].copy()
        dt = g_time_step[lo:hi].copy()

        t_end = g_time_end[lo:hi]

        # Direct views over global status buffers
        status = g_status_flags[lo:hi]
        total_steps = g_total_steps[lo:hi]
        rejected_steps = g_rejected_steps[lo:hi]

        # Initialize status and counters
        status[:] = ACTIVE
        total_steps[:] = 0
        rejected_steps[:] = 0

        # ----------------------------------------------------
        # ---------------- DENSE OUTPUT ----------------------
        # ----------------------------------------------------

        next_dense_time = t.copy()

        dense_spacing = (
            t_end - g_time_begin[lo:hi]
        ) / max(1, NDO - 1)

        # Initial status check and initial dense output
        for e in range(B):

            if (
                not np.isfinite(t[e])
                or not np.isfinite(t_end[e])
                or not np.all(np.isfinite(x[:, :, e]))
            ):
                status[e] = SINGULARITY_OR_NAN

            elif t[e] >= t_end[e]:
                status[e] = SUCCESS

            elif not np.isfinite(dt[e]) or dt[e] <= 0.0:
                status[e] = STEP_SIZE_LIMIT

            elif NDO > 0:

                gsid = lo + e
                idx = g_dense_index[gsid]

                if idx < NDO:

                    g_dense_time[idx, gsid] = t[e]

                    g_dense_state[
                        idx, :, gsid, :UPS
                    ] = x[:, :, e]

                    g_dense_index[gsid] += 1

                    next_dense_time[e] = min(
                        t[e] + dense_spacing[e],
                        t_end[e]
                    )

        # -- INITIALIZE WORK ARRAYS --
        k1 = np.empty_like(x)
        k2 = np.empty_like(x)
        k3 = np.empty_like(x)
        k4 = np.empty_like(x)
        k5 = np.empty_like(x)
        k6 = np.empty_like(x)

        x_temp = np.empty_like(x)
        x_new = np.empty_like(x)

        h = np.zeros(B, dtype=np.float64)

        # Model-specific workspace
        workspace = make_workspace(B)

        # ----------------------------------------------------
        # ---------------- MAIN SOLVER LOOP ------------------
        # ----------------------------------------------------
        for step in range(max_steps):

            active = status == ACTIVE

            if not np.any(active):
                break

            # - TIME STEP CLAMPING -
            for e in range(B):

                h[e] = 0.0

                if not active[e]:
                    continue

                remaining = t_end[e] - t[e]

                h[e] = min(
                    max(dt[e], MIN_STEP),
                    MAX_STEP,
                    remaining
                )

                # Check if time can advance numerically
                if h[e] <= 0.0 or t[e] + h[e] <= t[e]:

                    status[e] = STEP_SIZE_LIMIT
                    active[e] = False
                    h[e] = 0.0

            if not np.any(active):
                break

            # Safe evaluation time for inactive systems
            t_eval = np.where(active, t, 0.0)

            # -----------------------------------------------
            # ---------------- RKCK STAGES ------------------
            # -----------------------------------------------
            # ------ k1 ------
            ode_fun(
                active,
                t_eval,
                x,
                k1,
                up, sp, cp, cm,
                workspace
            )

            # ------ k2 ------
            x_temp[:] = x + h * (b21 * k1)

            ode_fun(
                active,
                t_eval + a2 * h,
                x_temp,
                k2,
                up, sp, cp, cm,
                workspace
            )

            # ------ k3 ------
            x_temp[:] = x + h * (b31 * k1 + b32 * k2)

            ode_fun(
                active,
                t_eval + a3 * h,
                x_temp,
                k3,
                up, sp, cp, cm,
                workspace
            )

            # ------ k4 ------
            x_temp[:] = x + h * (b41 * k1 + b42 * k2 + b43 * k3)

            ode_fun(
                active,
                t_eval + a4 * h,
                x_temp,
                k4,
                up, sp, cp, cm,
                workspace
            )

            # ------ k5 ------
            x_temp[:] = x + h * (b51 * k1 + b52 * k2 + b53 * k3 + b54 * k4)

            ode_fun(
                active,
                t_eval + a5 * h,
                x_temp,
                k5,
                up, sp, cp, cm,
                workspace
            )

            # ------ k6 ------

            x_temp[:] = x + h * (b61 * k1 + b62 * k2 + b63 * k3
                        + b64 * k4 + b65 * k5)

            ode_fun(
                active,
                t_eval + a6 * h,
                x_temp,
                k6,
                up, sp, cp, cm,
                workspace
            )

            # - CANDIDATE STATE -
            x_new[:] = x + h * (c1 * k1 + c2 * k2 + c3 * k3 + c4 * k4 + c5 * k5 + c6 * k6)

            # - ERROR ESTIMATION -
            error = np.abs(
                h * (ce1 * k1 + ce2 * k2 + ce3 * k3
                + ce4 * k4 + ce5 * k5 + ce6 * k6)
            ) + 1.0e-18

            # - SYSTEM LEVEL ERROR REDUCTION -
            for e in range(B):

                if not active[e]:
                    continue

                total_steps[e] += 1

                sys_ratio = 1.0e30
                finite = True

                for j in range(SD):
                    for u in range(UPS):

                        old_value = x[j, u, e]
                        new_value = x_new[j, u, e]

                        err = error[j, u, e]

                        if (
                            not np.isfinite(new_value)
                            or not np.isfinite(err)
                        ):
                            finite = False
                            continue

                        tol = max(
                            RTOL * max(
                                abs(new_value),
                                abs(old_value)
                            ),
                            ATOL
                        )

                        ratio = tol / err

                        sys_ratio = min(
                            sys_ratio,
                            ratio
                        )

                sys_ok = finite and sys_ratio >= 1.0

                # - ACCEPT STEP -
                if sys_ok:

                    x[:, :, e] = x_new[:, :, e]

                    # Update actual time
                    remaining = t_end[e] - t[e]

                    if h[e] >= remaining:
                        t[e] = t_end[e]
                    else:
                        t[e] += h[e]

                    # Time step adaptation
                    fac_ok = min(
                        5.0,
                        max(
                            0.2,
                            0.9 * sys_ratio**0.2
                        )
                    )

                    dt[e] = h[e] * fac_ok

                    # Dense output
                    if NDO > 0:

                        gsid = lo + e
                        idx = g_dense_index[gsid]

                        if (
                            idx < NDO
                            and t[e] >= next_dense_time[e]
                        ):

                            g_dense_time[idx, gsid] = t[e]

                            g_dense_state[
                                idx, :, gsid, :UPS
                            ] = x[:, :, e]

                            g_dense_index[gsid] += 1

                            next_dense_time[e] = min(
                                t[e] + dense_spacing[e],
                                t_end[e]
                            )

                    # Successful termination
                    if t[e] >= t_end[e]:
                        status[e] = SUCCESS

                # -------------------------------------------
                # --------------- REJECT STEP ---------------
                # -------------------------------------------

                else:

                    rejected_steps[e] += 1

                    # Cannot reduce step size any further
                    if h[e] <= MIN_STEP:

                        if finite:
                            status[e] = STEP_SIZE_LIMIT
                        else:
                            status[e] = SINGULARITY_OR_NAN

                        continue

                    if finite:

                        fac_bad = min(
                            0.5,
                            max(
                                0.1,
                                0.9 * sys_ratio**0.25
                            )
                        )

                    else:
                        fac_bad = 0.1

                    dt[e] = h[e] * fac_bad

        # ----------------------------------------------------
        # ---------------- FINAL STATUS ----------------------
        # ----------------------------------------------------

        for e in range(B):

            if status[e] == ACTIVE:
                status[e] = MAX_STEPS_REACHED

        # ----------------------------------------------------
        # ---------------- STORE BATCH DATA ------------------
        # ----------------------------------------------------

        g_actual_time[lo:hi] = t
        g_time_step[lo:hi] = dt

        # Restore original global memory layout
        g_actual_state[:, lo:hi, :UPS] = (
            x.transpose(0, 2, 1)
        )

    # --------------------------------------------------------
    # ---------------- PARALLEL DISPATCHER -------------------
    # --------------------------------------------------------

    @nb.njit(parallel=cpu_opts.parallel)
    def rkck45_coupled_solver(
            max_steps,
            batch_size,
            # State
            g_actual_time,
            g_time_end,
            g_time_begin,
            g_time_step,
            g_actual_state,
            # Parameters
            g_unit_params,
            g_system_params,
            g_control_params,
            g_coupling_matrices,
            # Dense output
            g_dense_index,
            g_dense_time,
            g_dense_state,
            # Status
            g_status_flags,
            g_total_steps,
            g_rejected_steps
        ):

        NS = g_actual_time.size

        num_batches = (NS + batch_size - 1) // batch_size

        for batch_id in nb.prange(num_batches):

            lo = batch_id * batch_size
            hi = min(lo + batch_size, NS)

            integrate_batch(
                lo, hi,
                max_steps,
                # State
                g_actual_time,
                g_time_end,
                g_time_begin,
                g_time_step,
                g_actual_state,
                # Parameters
                g_unit_params,
                g_system_params,
                g_control_params,
                g_coupling_matrices,
                # Dense output
                g_dense_index,
                g_dense_time,
                g_dense_state,
                # Status
                g_status_flags,
                g_total_steps,
                g_rejected_steps
            )

    return rkck45_coupled_solver