from __future__ import annotations
from dataclasses import asdict
import numpy as np
import numba as nb
from ...cpu_opts import CPUOpts
from .ckm1d_coupling import (
    make_coupling,
    make_dense_solver
)
from .ckm1d_local_rhs import make_local_rhs
from .ckm1d_acoustic_field import make_acoustic_field

from ..linalg.lapack import solve_inplace as lapack_solve
from ..linalg.gauss_elimination import solve_inplace as gauss_solve
from ..linalg.richardson import make_richardson

TWO_PI = 2.0 * np.pi

ODE_KWARGS = {
    "fastmath" : False
}


def make_model(model_spec, execution_spec, solver_spec,
               cpu_opts: CPUOpts, fused: bool = False):

    FUSED = fused
    local_rhs = make_local_rhs(fastmath=cpu_opts.fastmath)

    # GLOBAL CONSTANTS
    K = model_spec.nk
    AC = model_spec.ac

    if FUSED:
        acoustic_field_fused = make_acoustic_field(
        K,
        AC,
        fastmath=cpu_opts.fastmath
    )
    else:
        acoustic_field_fused = None

    TILE = execution_spec.tile
    UPS = execution_spec.ups

    NCF = model_spec.ncf
    NCT = model_spec.nct

    LIN_ATOL = solver_spec.lin_atol
    LIN_RTOL = solver_spec.lin_rtol
    LIN_MAX_ITER = solver_spec.lin_max_iter
    LIN_RELAXATION = solver_spec.lin_relaxation

    LIN_ATOL2 = np.float64(LIN_ATOL * LIN_ATOL)
    LIN_RTOL2 = np.float64(LIN_RTOL * LIN_RTOL)

    # --- ODE profiling configuration ---
    PROFILE = cpu_opts.profile

    P_LOCAL = 0
    P_FIELD = 1
    P_COEFF = 2
    P_EXPL = 3
    P_IMPL = 4

    if PROFILE:
        from ..cpu_timer import ticks, mark
    else:
        ticks = None
        mark = None


    ODE_KWARGS = {
        "fastmath": cpu_opts.fastmath,
        "error_model": "numpy",
    }

    (
        explicit_coupling,
        assemble_matrix,
        mat_vec_product
    ) = make_coupling(
        UPS,
        fastmath=cpu_opts.fastmath
    )

    if solver_spec.lin_solver == "dense_lapack":
        implicit_coupling, make_linear_workspace = make_dense_solver(
            UPS,
            assemble_matrix,
            lapack_solve
        )
    elif solver_spec.lin_solver == "dense_gauss":
        implicit_coupling, make_linear_workspace = make_dense_solver(
            UPS,
            assemble_matrix,
            gauss_solve
        )
    elif solver_spec.lin_solver == "matrix_free":
        richardson_solve, make_linear_workspace = make_richardson(
            UPS,
            mat_vec_product,
            solver_spec
        )

        @nb.njit
        def implicit_coupling(
            active,
            dx,
            cpf,
            cpt,
            cm,
            lin_ws
        ):
            richardson_solve(
                active,
                dx[2:4],
                (cpf, cpt, cm),
                lin_ws
            )

    else:
        raise NotImplementedError(
            f"CPU linear solver not implemented: "
            f"{solver_spec.lin_solver}"
        )

    @nb.njit
    def make_workspace(B):
        cpf = np.empty(
            (NCF, UPS, B),
            dtype=np.float64
        )
        cpt = np.empty(
            (NCT, UPS, B),
            dtype=np.float64
        )
        lin_ws = make_linear_workspace(B)

        if FUSED:
            field_ws = (
                np.empty((UPS, B), dtype=np.float64),
                np.empty((UPS, B), dtype=np.float64),
                np.empty((UPS, B), dtype=np.float64),
                np.empty((UPS, B), dtype=np.float64)
            )
            return cpf, cpt, lin_ws, field_ws

        else:
            return cpf, cpt, lin_ws


    if AC == "SW_N":
        @nb.njit(**ODE_KWARGS)
        def acoustic_field_1d_n(t, x, sp, dp):
            """
            t:  (B,)        # Dimensionless time
            x:  (UPS, B)    # Dimensionless bubble position
            sp: (NSP, B)    # Shared parameters
            dp: (4*K, B)    # Acoustic field parameters

            Returns:
                p, pt, px, ux: (UPS, B)
            """
            p  = np.zeros_like(x)
            pt = np.zeros_like(x)
            px = np.zeros_like(x)
            ux = np.zeros_like(x)

            w0 = TWO_PI * sp[1]
            l0 = TWO_PI * sp[2]
            u0 = sp[4]

            for i in range(K):
                amps  = dp[      i]
                omega = dp[  K + i]
                phase = dp[2*K + i]
                wave  = dp[3*K + i]

                th = w0 * omega * t + phase
                xh = l0 * wave  * x + phase

                st, ct = np.sin(th), np.cos(th)
                sx, cx = np.sin(xh), np.cos(xh)

                p  += amps * sx * st
                pt += amps * omega * sx * ct
                px += amps * wave  * cx * st
                ux += amps * u0 * cx * ct

            return p, pt, px, ux

        acoustic_field_1d = acoustic_field_1d_n

    elif AC == "SW_A":
        @nb.njit(**ODE_KWARGS)
        def acoustic_field_1d_a(t, x, sp, dp):
            """
            t:  (B,)
            x:  (UPS, B)
            sp: (NSP, B)
            dp: (4*K, B)

            Returns:
                p, pt, px, ux: (UPS, B)
            """
            p  = np.zeros_like(x)
            pt = np.zeros_like(x)
            px = np.zeros_like(x)
            ux = np.zeros_like(x)

            w0 = TWO_PI * sp[1]
            l0 = TWO_PI * sp[2]
            u0 = sp[4]

            for i in range(K):
                amps  = dp[      i]
                omega = dp[  K + i]
                phase = dp[2*K + i]
                wave  = dp[3*K + i]

                th = w0 * omega * t + phase
                xh = l0 * wave  * x + phase

                st, ct = np.sin(th), np.cos(th)
                sx, cx = np.sin(xh), np.cos(xh)

                p  += amps * cx * st
                pt += amps * omega * cx * ct
                px -= amps * wave  * sx * st
                ux -= amps * u0 * sx * ct

            return p, pt, px, ux

        acoustic_field_1d = acoustic_field_1d_a

    elif AC == "CONST":
        @nb.njit(**ODE_KWARGS)
        def acoustic_field_1d_c(t, x, sp, dp):
            """
            t:  (B,)
            x:  (UPS, B)
            sp: (NSP, B)
            dp: (4*K, B)

            Returns:
                p, pt, px, ux: (UPS, B)
            """
            p_env  = np.zeros_like(t)
            pt_env = np.zeros_like(t)

            w0 = TWO_PI * sp[1]

            for i in range(K):
                amps  = dp[      i]
                omega = dp[  K + i]
                phase = dp[2*K + i]

                th = w0 * omega * t + phase

                st, ct = np.sin(th), np.cos(th)

                p_env  += amps * st
                pt_env += amps * omega * ct

            p  = np.empty_like(x)
            pt = np.empty_like(x)
            px = np.zeros_like(x)
            ux = np.zeros_like(x)

            for j in range(x.shape[0]):
                p[j, :]  = p_env
                pt[j, :] = pt_env

            return p, pt, px, ux

        acoustic_field_1d = acoustic_field_1d_c

    else:
        raise NotImplementedError


    @nb.njit(**ODE_KWARGS)
    def ode_fun(
            active,
            t, x, dx,
            up, sp, cp, cm,
            workspace
        ):
        """
            t       : (B,)
            x       : (SD, UPS, B)
            dx      : (SD, UPS, B)

            up      : (NUP, UPS, B)
            sp      : (NSP, B)
            cp      : (NCP, B)
            cm      : (NCM, UPS, UPS, B)

            active  : (B,)

            physics_ws:
                cpf
                cpt
                lin_ws
        """

        if PROFILE:
            physics_ws, timer_buf, ode_ticks = workspace
            stamp = ticks(timer_buf)    # pyright: ignore[reportOptionalCall]

        else:
            physics_ws = workspace

        if FUSED:
            cpf, cpt, lin_ws, field_ws = physics_ws

        else:
            cpf, cpt, lin_ws = physics_ws

        # --- Local state preparation ---
        if not FUSED:
            x0 = np.where(active, x[0], 1.0)
            x1 = np.where(active, x[1], 0.0)
            x2 = np.where(active, x[2], 0.0)
            x3 = np.where(active, x[3], 0.0)

            rx0 = 1.0 / x0
            p = rx0 ** sp[0]

        if PROFILE:
            stamp = mark(
                timer_buf, ode_ticks, P_LOCAL, stamp
            )   # pyright: ignore[reportOptionalCall]

        # --- Acoustic field evaluation ---
        if FUSED:
            pa, pat, pax, uax = field_ws

            acoustic_field_fused(
                active,
                t, x[1],
                sp, cp,
                pa, pat, pax, uax)  # pyright: ignore[reportOptionalCall]

        else:
            pa, pat, pax, uax = acoustic_field_1d(
                t, x1, sp, cp
            )

        if PROFILE:
            stamp = mark(
                timer_buf, ode_ticks, P_FIELD, stamp
            )   # pyright: ignore[reportOptionalCall]

        # --- Local RHS and coupling preparation ---
        if FUSED:
            local_rhs(
                active,
                x, dx,
                up, sp,
                pa, pat, pax, uax,
                cpf, cpt
            )

            if PROFILE:
                stamp = mark(
                    timer_buf, ode_ticks, P_LOCAL, stamp
                )   # pyright: ignore[reportOptionalCall]

        else:
            # --- Original uncoupled RHS ---
            N = (up[0] + up[1]*x2) * p \
                - up[2] * (1.0 + up[7]*x2) \
                - up[3] * rx0 \
                - up[4]*x2*rx0 \
                - 1.5 * (1.0 - up[7]*x2*(1.0/3.0))*x2*x2 \
                - (1.0 + up[7]*x2)*up[5]*pa \
                - up[6]*pat*x0 \
                + up[8]*x3*x3

            D = x0 - up[7]*x0*x2 + up[4]*up[7]

            rD = 1.0 / np.where(active, D, 1.0)

            Fb1 = -up[10]*x0*x0*x0*pax

            Fd = -up[11]*x0*(x3*sp[3] - uax)

            dx[0] = np.where(active, x2, 0.0)
            dx[1] = np.where(active, x3, 0.0)
            dx[2] = np.where(active, N*rD, 0.0)
            dx[3] = np.where(
                active,
                3.0*(Fb1+Fd)*up[9]*rx0*rx0*rx0
                - 3.0*x2*rx0*x3,
                0.0
            )

            if PROFILE:
                stamp = mark(
                    timer_buf, ode_ticks, P_LOCAL, stamp
                )   # pyright: ignore[reportOptionalCall]

            # - COUPLING FACTORS -
            cpf[0] = rD
            cpf[1] = x3 * rD
            cpf[2] = x2 * rx0   # pyright: ignore[reportOperatorIssue]
            cpf[3] = rx0 * rx0  # pyright: ignore[reportOperatorIssue]

            # - COUPLING TERMS -
            x02 = x0 * x0       # pyright: ignore[reportOperatorIssue]
            x03 = x02 * x0

            x22 = x2 * x2       # pyright: ignore[reportOperatorIssue]
            x32 = x3 * x3       # pyright: ignore[reportOperatorIssue]

            cpt[0] = x0 * x22
            cpt[1] = x02 * x2
            cpt[2] = x02 * x2 * x3
            cpt[3] = x03 * x3
            cpt[4] = x03 * x32
            cpt[5] = x02
            cpt[6] = x03
            cpt[7] = x1

            if PROFILE:
                stamp = mark(
                    timer_buf, ode_ticks, P_COEFF, stamp
                )   # pyright: ignore[reportOptionalCall]

        # - EXPLICIT COUPLING -
        explicit_coupling(
            active,
            dx,
            cpf,
            cpt,
            cm
        )

        if PROFILE:
            stamp = mark(
                timer_buf, ode_ticks, P_EXPL, stamp
            )   # pyright: ignore[reportOptionalCall]

        # - IMPLICIT COUPLING -
        implicit_coupling(
            active,
            dx,
            cpf,
            cpt,
            cm,
            lin_ws
        )

        if PROFILE:
            stamp = mark(
                timer_buf, ode_ticks, P_IMPL, stamp
            )   # pyright: ignore[reportOptionalCall]

    @nb.njit
    def event_fun(
            active,
            t, x, g,
            up, sp, cp
        ):
        """
        active : (B,)
        t      : (B,)
        x      : (SD, UPS, B)
        g      : (B,)

        up     : (NUP, UPS, B)
        sp     : (NSP, B)
        cp     : (NCP, B)
        """

        B = x.shape[2]

        for e in range(B):

            if not active[e]:
                continue

            min_gap = 1.0e30

            for i in range(UPS - 1):

                ri = x[0, i, e] * up[12, i, e]
                rj = x[0, i+1, e] * up[12, i+1, e]

                xi = x[1, i, e]
                xj = x[1, i+1, e]

                gap = abs(xi - xj) - (ri + rj) * 1.1

                if not np.isfinite(gap):
                    min_gap = np.nan
                    break

                min_gap = min(min_gap, gap)

            g[e] = min_gap

    return ode_fun, event_fun, make_workspace
