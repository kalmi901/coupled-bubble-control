from __future__ import annotations
from dataclasses import asdict
import numpy as np
import numba as nb
from ...cpu_opts import CPUOpts

TWO_PI = 2.0 * np.pi

ODE_KWARGS = {
    "fastmath" : False
}


def make_model(model_spec, execution_spec, solver_spec,
               cpu_opts: CPUOpts):
    # GLOBAL CONSTANTS
    K = model_spec.nk
    AC = model_spec.ac
    TILE = execution_spec.tile
    UPS = execution_spec.ups

    LIN_ATOL = solver_spec.lin_atol
    LIN_RTOL = solver_spec.lin_rtol
    LIN_MAX_ITER = solver_spec.lin_max_iter
    LIN_RELAXATION = solver_spec.lin_relaxation

    LIN_ATOL2 = np.float64(LIN_ATOL * LIN_ATOL)
    LIN_RTOL2 = np.float64(LIN_RTOL * LIN_RTOL)

    ODE_KWARGS = {
        "fastmath": cpu_opts.fastmath,
        "error_model": "numpy",
    }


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
            up, sp, cp
        ):
        """
            t       # (B,)
            x       # (SD, UPS, B)
            dx      # (SD, UPS, B)
            up      # (NUP, UPS, B)
            sp      # (NSP, B)
            cp      # (NCP, B)
            active  # (B,)
        """

        x0 = np.where(active, x[0], 1.0)
        x1 = np.where(active, x[1], 0.0)
        x2 = np.where(active, x[2], 0.0)
        x3 = np.where(active, x[3], 0.0)

        rx0 = 1.0 / x0
        p = rx0 ** sp[0]

        pa, pat, pax, uax = acoustic_field_1d(
            t, x1, sp, cp
        )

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

    return ode_fun
