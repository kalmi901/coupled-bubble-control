from __future__ import annotations

import numpy as np
import numba as nb

from .rkck45_stages import make_stage_op, make_finalize

from ..cpu_opts import CPUOpts

from ..common.rkck45_coefficients import (
    A, B21, B31, B41, B51, B61, C, CE
)

from ..common.solver_status import (
    ACTIVE,
    SUCCESS,
    EVENT_TERMINAL,
    MAX_STEPS_REACHED,
    STEP_SIZE_LIMIT,
    SINGULARITY_OR_NAN
)


def make_kernel(
        ode_fun,
        event_fun,
        make_workspace,
        model_spec,
        execution_spec,
        solver_spec,
        cpu_opts: CPUOpts,
        fused: bool = False
    ):

    # --- Model Configuration ---
    SD = model_spec.sd
    NE = model_spec.ne

    # --- Execution Configuration ---
    UPS = execution_spec.ups
    NDO = execution_spec.ndo

    # --- Solver Configuration ---
    MIN_STEP = solver_spec.min_step
    MAX_STEP = solver_spec.max_step

    ATOL = solver_spec.atol
    RTOL = solver_spec.rtol
    ETOL = solver_spec.etol

    # --- Cash-Karp Coefficients ---
    a2, a3, a4, a5, a6 = A

    b21 = B21
    b31, b32 = B31
    b41, b42, b43 = B41
    b51, b52, b53, b54 = B51
    b61, b62, b63, b64, b65 = B61

    c1, c2, c3, c4, c5, c6 = C
    ce1, ce2, ce3, ce4, ce5, ce6 = CE

    FUSED = fused
    stage2 = make_stage_op(SD, UPS, (b21,))
    stage3 = make_stage_op(SD, UPS, B31)
    stage4 = make_stage_op(SD, UPS, B41)
    stage5 = make_stage_op(SD, UPS, B51)
    stage6 = make_stage_op(SD, UPS, B61)

    finalize = make_finalize(SD, UPS, C, CE)

    # --- Profiling configuration ---
    PROFILE = cpu_opts.profile

    P_PREP = 0
    P_RK = 1
    P_ODE = 2
    P_EVENT = 3
    P_ADAPT = 4
    P_TOTAL = 5

    P_ODE_DETAIL_BEGIN = 6
    N_ODE_PROFILE_COUNTERS = 5
    N_PROFILE_COUNTERS = P_ODE_DETAIL_BEGIN + N_ODE_PROFILE_COUNTERS

    if PROFILE:
        from .cpu_timer import ticks, mark, QPC_FREQ
    else:
        ticks = None
        mark = None
        QPC_FREQ = 1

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
            g_actual_event,
            g_status_flags,
            g_total_steps,
            g_rejected_steps
        ):

        B = hi - lo

        if PROFILE:
            timer_buf = np.empty(1, dtype=np.int64)
            profile_ticks = np.zeros(N_PROFILE_COUNTERS, dtype=np.int64)
            batch_start = ticks(timer_buf)  # pyright: ignore[reportOptionalCall]
        else:
            profile_ticks = None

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
        actual_event = g_actual_event[lo:hi]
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

        # -- INITIAL EVENT EVALUATION --
        if NE > 0:
            actual_event[:] = np.nan
            next_event = np.empty(B, dtype=np.float64)

            event_fun(
                status != SINGULARITY_OR_NAN,
                t, x, actual_event,
                up, sp, cp
            )

            for e in range(B):

                if status[e] != ACTIVE:
                    continue

                if not np.isfinite(actual_event[e]):
                    status[e] = SINGULARITY_OR_NAN

                elif abs(actual_event[e]) < ETOL:
                    status[e] = EVENT_TERMINAL

        # -- INITIALIZE WORK ARRAYS --
        k1 = np.empty_like(x)
        k2 = np.empty_like(x)
        k3 = np.empty_like(x)
        k4 = np.empty_like(x)
        k5 = np.empty_like(x)
        k6 = np.empty_like(x)

        x_temp = np.empty_like(x)
        x_new = np.empty_like(x)

        if FUSED:
            error = np.empty_like(x)

        h = np.zeros(B, dtype=np.float64)

        # Model-specific workspace
        physics_ws = make_workspace(B)

        if PROFILE:
            workspace = (
                physics_ws,
                timer_buf,
                profile_ticks[P_ODE_DETAIL_BEGIN:]  # pyright: ignore[reportOptionalSubscript]
            )
        else:
            workspace = physics_ws

        # ----------------------------------------------------
        # ---------------- MAIN SOLVER LOOP ------------------
        # ----------------------------------------------------
        for step in range(max_steps):

            if PROFILE:
                stamp = ticks(timer_buf)    # pyright: ignore[reportOptionalCall]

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

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_PREP, stamp
                )   # pyright: ignore[reportOptionalCall]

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

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_ODE, stamp
                )   # pyright: ignore[reportOptionalCall]

            # ------ k2 ------
            if FUSED:
                stage2(
                    x_temp, x, h,
                    k1, k2, k3, k4, k5
                )
            else:
                x_temp[:] = x + h * (b21 * k1)

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_RK, stamp
                )   # pyright: ignore[reportOptionalCall]

            ode_fun(
                active,
                t_eval + a2 * h,
                x_temp,
                k2,
                up, sp, cp, cm,
                workspace
            )

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_ODE, stamp
                )   # pyright: ignore[reportOptionalCall]

            # ------ k3 ------
            if FUSED:
                stage3(
                    x_temp, x, h,
                    k1, k2, k3, k4, k5
                )
            else:
                x_temp[:] = x + h * (b31 * k1 + b32 * k2)

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_RK, stamp
                )   # pyright: ignore[reportOptionalCall]

            ode_fun(
                active,
                t_eval + a3 * h,
                x_temp,
                k3,
                up, sp, cp, cm,
                workspace
            )

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_ODE, stamp
                )   # pyright: ignore[reportOptionalCall]

            # ------ k4 ------
            if FUSED:
                stage4(
                    x_temp, x, h,
                    k1, k2, k3, k4, k5
                )
            else:
                x_temp[:] = x + h * (b41 * k1 + b42 * k2 + b43 * k3)

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_RK, stamp
                )   # pyright: ignore[reportOptionalCall]

            ode_fun(
                active,
                t_eval + a4 * h,
                x_temp,
                k4,
                up, sp, cp, cm,
                workspace
            )

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_ODE, stamp
                )   # pyright: ignore[reportOptionalCall]

            # ------ k5 ------
            if FUSED:
                stage5(
                    x_temp, x, h,
                    k1, k2, k3, k4, k5
                )
            else:
                x_temp[:] = x + h * (b51 * k1 + b52 * k2 + b53 * k3 + b54 * k4)

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_RK, stamp
                )   # pyright: ignore[reportOptionalCall]

            ode_fun(
                active,
                t_eval + a5 * h,
                x_temp,
                k5,
                up, sp, cp, cm,
                workspace
            )

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_ODE, stamp
                )   # pyright: ignore[reportOptionalCall]

            # ------ k6 ------
            if FUSED:
                stage6(
                    x_temp, x, h,
                    k1, k2, k3, k4, k5
                )
            else:
                x_temp[:] = x + h * (b61 * k1 + b62 * k2 + b63 * k3
                            + b64 * k4 + b65 * k5)

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_RK, stamp
                )   # pyright: ignore[reportOptionalCall]

            ode_fun(
                active,
                t_eval + a6 * h,
                x_temp,
                k6,
                up, sp, cp, cm,
                workspace
            )

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_ODE, stamp
                )   # pyright: ignore[reportOptionalCall]

            # - CANDIDATE STATE -
            if FUSED:
                finalize(
                    x_new, error,
                    x, h,
                    k1, k2, k3, k4, k5, k6
                )
            else:
                x_new[:] = x + h * (c1 * k1 + c2 * k2 + c3 * k3 + c4 * k4 + c5 * k5 + c6 * k6)

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_RK, stamp
                )   # pyright: ignore[reportOptionalCall]

            # - CANDIDATE EVENT VALUE -
            if NE > 0:
                event_fun(
                    active,
                    t_eval + h,
                    x_new, next_event,
                    up, sp, cp
                )

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_EVENT, stamp
                )   # pyright: ignore[reportOptionalCall]

            # - ERROR ESTIMATION -
            if not FUSED:
                error = np.abs(
                    h * (ce1 * k1 + ce2 * k2 + ce3 * k3
                    + ce4 * k4 + ce5 * k5 + ce6 * k6)
                ) + 1.0e-18

                if PROFILE:
                    stamp = mark(
                        timer_buf, profile_ticks, P_RK, stamp
                    )   # pyright: ignore[reportOptionalCall]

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
                        sys_ratio = min(sys_ratio, ratio)

                # - EVENT CORRECTION -
                if NE > 0:
                    finite = (
                        finite
                        and np.isfinite(next_event[e])
                    )

                    if finite:
                        g_old = actual_event[e]
                        g_new = next_event[e]
                        has_crossing = g_old * g_new < 0.0

                        if has_crossing:
                            rejected_steps[e] += 1
                            if h[e] <= MIN_STEP:
                                status[e] = STEP_SIZE_LIMIT

                            else:
                                abs_old = abs(g_old)
                                denom = abs_old + abs(g_new)

                                event_ratio = (
                                    abs_old / (denom + 1.0e-15)
                                ) * 0.99

                                dt[e] = h[e] * event_ratio

                            continue

                sys_ok = finite and sys_ratio >= 1.0

                # - ACCEPT STEP -
                if sys_ok:

                    x[:, :, e] = x_new[:, :, e]

                    if NE > 0:
                        actual_event[e] = next_event[e]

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

                    # - TERMINATION -
                    if t[e] >= t_end[e]:
                        status[e] = SUCCESS

                    elif NE > 0:
                        if abs(actual_event[e]) < ETOL:
                            status[e] = EVENT_TERMINAL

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

            if PROFILE:
                stamp = mark(
                    timer_buf, profile_ticks, P_ADAPT, stamp
                )   # pyright: ignore[reportOptionalCall]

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

        if PROFILE:
            profile_ticks[P_TOTAL] = (          # pyright: ignore[reportOptionalSubscript]
                ticks(timer_buf) - batch_start  # pyright: ignore[reportOptionalCall]
            )

        return profile_ticks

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
            g_actual_event,
            g_status_flags,
            g_total_steps,
            g_rejected_steps
        ):

        NS = g_actual_time.size

        num_batches = (NS + batch_size - 1) // batch_size

        if PROFILE:
            all_ticks = np.empty(
                (num_batches, N_PROFILE_COUNTERS),
                dtype=np.int64
            )

        for batch_id in nb.prange(num_batches):

            lo = batch_id * batch_size
            hi = min(lo + batch_size, NS)

            batch_ticks = integrate_batch(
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
                g_actual_event,
                g_status_flags,
                g_total_steps,
                g_rejected_steps
            )

            if PROFILE:
                for p in range(N_PROFILE_COUNTERS):
                    all_ticks[batch_id, p] = batch_ticks[p]

        if PROFILE:

            sums = np.zeros(
                N_PROFILE_COUNTERS,
                dtype=np.int64
            )

            for b in range(num_batches):
                for p in range(N_PROFILE_COUNTERS):
                    sums[p] += all_ticks[b, p]

            total = sums[P_TOTAL]

            if total > 0:

                names = (
                    "PREP ",
                    "RK   ",
                    "ODE  ",
                    "EVENT",
                    "ADAPT"
                )

                print("")
                print("---- CPU PHASE PROFILE ----")
                print("Phase | Time [ms] | Share [%]")

                accounted = 0

                for p in range(P_TOTAL):
                    elapsed = sums[p]
                    accounted += elapsed

                    print(
                        names[p],
                        elapsed * 1.0e3 / QPC_FREQ,
                        100.0 * elapsed / total
                    )

                other = total - accounted

                print(
                    "OTHER",
                    other * 1.0e3 / QPC_FREQ,
                    100.0 * other / total
                )

                print(
                    "TOTAL",
                    total * 1.0e3 / QPC_FREQ,
                    100.0
                )

                print("---------------------------")

            ode_total = sums[P_ODE]

            if ode_total > 0:

                ode_names = (
                    "LOCAL",
                    "FIELD",
                    "COEFF",
                    "EXPL ",
                    "IMPL "
                )

                print("")
                print("---- ODE PHASE PROFILE ----")
                print("Phase | Time [ms] | ODE [%] | Total [%]")

                ode_accounted = 0

                for p in range(N_ODE_PROFILE_COUNTERS):
                    elapsed = sums[P_ODE_DETAIL_BEGIN + p]
                    ode_accounted += elapsed

                    print(
                        ode_names[p],
                        elapsed * 1.0e3 / QPC_FREQ,
                        100.0 * elapsed / ode_total,
                        100.0 * elapsed / total
                    )

                ode_other = ode_total - ode_accounted

                print(
                    "OTHER",
                    ode_other * 1.0e3 / QPC_FREQ,
                    100.0 * ode_other / ode_total,
                    100.0 * ode_other / total
                )

                print("---------------------------")

    return rkck45_coupled_solver