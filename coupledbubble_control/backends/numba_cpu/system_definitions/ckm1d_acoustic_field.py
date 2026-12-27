import numpy as np
import numba as nb


TWO_PI = 2.0 * np.pi


def make_acoustic_field_fused(K, AC, fastmath=False):

    if AC not in ("SW_N", "SW_A", "CONST"):
        raise NotImplementedError(AC)

    IS_CONST = AC == "CONST"
    IS_NODE = AC == "SW_N"

    @nb.njit(
        fastmath=fastmath,
        error_model="numpy"
    )
    def evaluate(
            active,
            t, x,
            sp, dp,
            p, pt, px, ux
        ):

        UPS, B = x.shape

        for e in range(B):

            # --- Inactive systems ---
            if not active[e]:
                for u in range(UPS):

                    p[u, e] = 0.0
                    pt[u, e] = 0.0
                    px[u, e] = 0.0
                    ux[u, e] = 0.0

                continue

            # --- System-level parameters ---

            w0 = TWO_PI * sp[1, e]

            # --------------------------------------------
            # -------- SPATIALLY CONSTANT FIELD ---------
            # --------------------------------------------

            if IS_CONST:
                p_env = 0.0
                pt_env = 0.0

                for k in range(K):
                    amp = dp[k, e]
                    omega = dp[K + k, e]
                    phase = dp[2*K + k, e]

                    th = w0 * omega * t[e] + phase

                    st = np.sin(th)
                    ct = np.cos(th)

                    p_env += amp * st
                    pt_env += amp * omega * ct

                for u in range(UPS):
                    p[u, e] = p_env
                    pt[u, e] = pt_env
                    px[u, e] = 0.0
                    ux[u, e] = 0.0

            # --------------------------------------------
            # ----------- STANDING WAVE FIELD ------------
            # --------------------------------------------

            else:

                l0 = TWO_PI * sp[2, e]
                u0 = sp[4, e]

                # Initialize accumulators

                for u in range(UPS):

                    p[u, e] = 0.0
                    pt[u, e] = 0.0
                    px[u, e] = 0.0
                    ux[u, e] = 0.0

                # Harmonic components

                for k in range(K):
                    amp = dp[k, e]
                    omega = dp[K + k, e]
                    phase = dp[2*K + k, e]
                    wave = dp[3*K + k, e]

                    # Time dependence:
                    # evaluated once per environment
                    # and harmonic component

                    th = w0 * omega * t[e] + phase

                    st = np.sin(th)
                    ct = np.cos(th)

                    # Spatial dependence:
                    # evaluated for each bubble

                    for u in range(UPS):
                        xh = l0 * wave * x[u, e] + phase

                        sx = np.sin(xh)
                        cx = np.cos(xh)

                        if IS_NODE:

                            p[u, e] += amp * sx * st

                            pt[u, e] += (
                                amp * omega * sx * ct
                            )

                            px[u, e] += (
                                amp * wave * cx * st
                            )

                            ux[u, e] += (
                                amp * u0 * cx * ct
                            )

                        else:

                            p[u, e] += amp * cx * st

                            pt[u, e] += (
                                amp * omega * cx * ct
                            )

                            px[u, e] -= (
                                amp * wave * sx * st
                            )

                            ux[u, e] -= (
                                amp * u0 * sx * ct
                            )

    return evaluate


def make_acoustic_field_np(K, AC, fastmath=False):

    if AC not in ("SW_N", "SW_A", "CONST"):
        raise NotImplementedError(AC)

    IS_CONST = AC == "CONST"
    IS_NODE = AC == "SW_N"

    @nb.njit(
        fastmath=fastmath,
        error_model="numpy"
    )
    def evaluate(
            active,
            t, x,
            sp, dp,
            p, pt, px, ux
        ):
        """
        t:  (B,)
        x:  (UPS, B)
        sp: (NSP, B)
        dp: (4*K, B)

        p, pt, px, ux: (UPS, B)

        All output arrays are supplied by the caller.

        Inactive systems are handled through the
        masked state supplied by the ODE function.
        """

        # --- Initialize output buffers ---

        p.fill(0.0)
        pt.fill(0.0)
        px.fill(0.0)
        ux.fill(0.0)

        w0 = TWO_PI * sp[1]

        # --------------------------------------------
        # -------- SPATIALLY CONSTANT FIELD ---------
        # --------------------------------------------

        if IS_CONST:

            # Reuse the first bubble's output buffers
            # for the system-level accumulators.

            p_env = p[0, :]
            pt_env = pt[0, :]

            for i in range(K):

                amps = dp[i]
                omega = dp[K + i]
                phase = dp[2*K + i]

                th = w0 * omega * t + phase

                st, ct = np.sin(th), np.cos(th)

                p_env += amps * st
                pt_env += amps * omega * ct

            # Broadcast the spatially constant field
            # to the remaining bubbles.

            for j in range(1, x.shape[0]):
                p[j, :] = p_env
                pt[j, :] = pt_env

        # --------------------------------------------
        # ----------- STANDING WAVE FIELD ------------
        # --------------------------------------------

        else:

            l0 = TWO_PI * sp[2]
            u0 = sp[4]

            for i in range(K):

                amps = dp[i]
                omega = dp[K + i]
                phase = dp[2*K + i]
                wave = dp[3*K + i]

                th = w0 * omega * t + phase
                xh = l0 * wave * x + phase

                st, ct = np.sin(th), np.cos(th)
                sx, cx = np.sin(xh), np.cos(xh)

                if IS_NODE:
                    p += amps * sx * st
                    pt += amps * omega * sx * ct
                    px += amps * wave * cx * st
                    ux += amps * u0 * cx * ct

                else:
                    p += amps * cx * st
                    pt += amps * omega * cx * ct
                    px -= amps * wave * sx * st
                    ux -= amps * u0 * sx * ct

    return evaluate
