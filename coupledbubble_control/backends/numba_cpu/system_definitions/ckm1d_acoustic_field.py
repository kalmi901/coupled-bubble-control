import numpy as np
import numba as nb


TWO_PI = 2.0 * np.pi


def make_acoustic_field(K, AC, fastmath=False):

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