import numba as nb


def make_local_rhs(fastmath=False):

    @nb.njit(
        fastmath=fastmath,
        error_model="numpy"
    )
    def local_rhs_fused(
            active,
            x, dx,
            up, sp,
            pa, pat, pax, uax,
            cpf, cpt
        ):

        UPS = x.shape[1]
        B = x.shape[2]

        for u in range(UPS):
            for e in range(B):
                if not active[e]:

                    dx[0, u, e] = 0.0
                    dx[1, u, e] = 0.0
                    dx[2, u, e] = 0.0
                    dx[3, u, e] = 0.0

                    cpf[0, u, e] = 1.0
                    cpf[1, u, e] = 0.0
                    cpf[2, u, e] = 0.0
                    cpf[3, u, e] = 1.0

                    for c in range(8):
                        cpt[c, u, e] = 0.0

                    cpt[5, u, e] = 1.0
                    cpt[6, u, e] = 1.0

                    continue

                # --- Local state ---
                x0 = x[0, u, e]
                x1 = x[1, u, e]
                x2 = x[2, u, e]
                x3 = x[3, u, e]

                rx0 = 1.0 / x0
                p = rx0 ** sp[0, e]

                # --- Radial equation ---

                N = (
                    (up[0, u, e] + up[1, u, e] * x2) * p
                    - up[2, u, e] * (1.0 + up[7, u, e] * x2)
                    - up[3, u, e] * rx0
                    - up[4, u, e] * x2 * rx0
                    - 1.5 * (
                        1.0 - up[7, u, e] * x2 * (1.0 / 3.0)
                    ) * x2 * x2
                    - (1.0 + up[7, u, e] * x2)
                    * up[5, u, e] * pa[u, e]
                    - up[6, u, e] * pat[u, e] * x0
                    + up[8, u, e] * x3 * x3
                )

                D = (
                    x0 - up[7, u, e] * x0 * x2
                    + up[4, u, e] * up[7, u, e]
                )

                rD = 1.0 / D

                # --- Translational equation ---

                Fb1 = (
                    -up[10, u, e] * x0 * x0 * x0 * pax[u, e]
                )

                Fd = (
                    -up[11, u, e] * x0
                    * (x3 * sp[3, e] - uax[u, e])
                )

                # --- Uncoupled RHS ---

                dx[0, u, e] = x2
                dx[1, u, e] = x3
                dx[2, u, e] = N * rD

                dx[3, u, e] = (
                    3.0 * (Fb1 + Fd) * up[9, u, e]
                    * rx0 * rx0 * rx0
                    - 3.0 * x2 * rx0 * x3
                )

                # --- Coupling factors ---

                cpf[0, u, e] = rD
                cpf[1, u, e] = x3 * rD
                cpf[2, u, e] = x2 * rx0
                cpf[3, u, e] = rx0 * rx0

                # --- Coupling terms ---

                x02 = x0 * x0
                x03 = x02 * x0

                x22 = x2 * x2
                x32 = x3 * x3

                cpt[0, u, e] = x0 * x22
                cpt[1, u, e] = x02 * x2
                cpt[2, u, e] = x02 * x2 * x3
                cpt[3, u, e] = x03 * x3
                cpt[4, u, e] = x03 * x32
                cpt[5, u, e] = x02
                cpt[6, u, e] = x03
                cpt[7, u, e] = x1

    return local_rhs_fused
