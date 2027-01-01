from __future__ import annotations

import numpy as np
import numba as nb


def make_richardson(
        UPS,
        mat_vec_product,
        solver_spec
    ):

    ATOL2 = solver_spec.lin_atol ** 2
    RTOL2 = solver_spec.lin_rtol ** 2

    MAX_ITER = solver_spec.lin_max_iter
    OMEGA = solver_spec.lin_relaxation

    # ----------------------------------------------------
    # ---------------- WORKSPACE -------------------------
    # ----------------------------------------------------

    @nb.njit
    def make_workspace(B):

        v = np.empty(
            (2, UPS, B),
            dtype=np.float64
        )

        r = np.empty_like(v)

        tol2 = np.empty(
            B,
            dtype=np.float64
        )

        pending = np.empty(
            B,
            dtype=np.bool_
        )

        return v, r, tol2, pending

    # ----------------------------------------------------
    # ---------------- RICHARDSON SOLVER -----------------
    # ----------------------------------------------------

    @nb.njit
    def solve_inplace(
            active,
            b,
            operator_args,
            workspace
        ):
        """
        Batched matrix-free Richardson iteration.

        Solve:

            A @ v = b

        Vector layout:

            b, v, r : (2, UPS, B)

        The RHS is preserved throughout the iteration.
        On return, b contains the computed solution.

        operator_args contains the model-specific
        arguments required by mat_vec_product().
        """

        v, r, tol2, pending = workspace

        B = active.size
        remaining = 0

        # ------------------------------------------------
        # ---------------- INITIALIZATION ----------------
        # ------------------------------------------------

        for e in range(B):

            pending[e] = active[e]

            if not active[e]:
                continue

            remaining += 1

            bnorm2 = 0.0

            for i in range(UPS):

                br = b[0, i, e]
                bt = b[1, i, e]

                # Initial guess: v = b
                v[0, i, e] = br
                v[1, i, e] = bt

                bnorm2 += br * br + bt * bt

            tol2[e] = max(ATOL2, RTOL2 * bnorm2)

        if remaining == 0:
            return

        # ------------------------------------------------
        # ---------------- ITERATION ---------------------
        # ------------------------------------------------

        for _ in range(MAX_ITER):

            # r := A @ v
            mat_vec_product(
                pending,
                v,
                r,
                operator_args
            )

            for e in range(B):

                if not pending[e]:
                    continue

                rnorm2 = 0.0

                # r := b - A @ v
                for i in range(UPS):

                    rr = b[0, i, e] - r[0, i, e]
                    rt = b[1, i, e] - r[1, i, e]

                    r[0, i, e] = rr
                    r[1, i, e] = rt

                    rnorm2 += rr * rr + rt * rt

                # Convergence check
                if rnorm2 < tol2[e]:

                    pending[e] = False
                    remaining -= 1

                else:
                    # Richardson update
                    for i in range(UPS):

                        v[0, i, e] += (
                            OMEGA * r[0, i, e]
                        )

                        v[1, i, e] += (
                            OMEGA * r[1, i, e]
                        )

            if remaining == 0:
                break

        # ------------------------------------------------
        # ---------------- WRITE BACK --------------------
        # ------------------------------------------------

        for i in range(UPS):
            for e in range(B):

                if active[e]:

                    b[0, i, e] = v[0, i, e]
                    b[1, i, e] = v[1, i, e]

    return solve_inplace, make_workspace
