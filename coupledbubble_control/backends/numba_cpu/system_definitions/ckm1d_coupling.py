from __future__ import annotations

import numpy as np
import numba as nb


# --------------------------------------------------------
# ---------------- DISTANCE FUNCTIONS --------------------
# --------------------------------------------------------

@nb.njit(inline="always", error_model="numpy")
def distance_terms(xi, xj):

    delta = xi - xj

    s = (
        (1.0 if delta > 0.0 else 0.0)
        - (1.0 if delta < 0.0 else 0.0)
    )

    r_delta = 1.0 / max(abs(delta), 1.0e-30)

    r_delta2 = r_delta * r_delta
    sr_delta2 = s * r_delta2
    r_delta3 = r_delta2 * r_delta

    return r_delta, sr_delta2, r_delta3


# --------------------------------------------------------
# ---------------- COUPLING FACTORY ----------------------
# --------------------------------------------------------

def make_coupling(UPS, fastmath=False):

    COUPLING_KWARGS = {
        "fastmath": fastmath,
        "error_model": "numpy",
    }

    # ----------------------------------------------------
    # ---------------- EXPLICIT COUPLING -----------------
    # ----------------------------------------------------

    @nb.njit(**COUPLING_KWARGS)
    def explicit_coupling(
            active,
            dx,
            cpf,
            cpt,
            cm
        ):

        B = active.size

        for i in range(UPS):
            for e in range(B):

                if not active[e]:
                    continue

                xi = cpt[7, i, e]

                # Accumulators
                sum_rad_g0 = 0.0
                sum_rad_g1 = 0.0

                sum_trn_ng = 0.0
                sum_trn_g2 = 0.0
                sum_trn_g3 = 0.0

                for j in range(UPS):

                    # No self-coupling
                    if i == j:
                        continue

                    xj = cpt[7, j, e]

                    r_delta, sr_delta2, r_delta3 = (
                        distance_terms(xi, xj)
                    )

                    # Coupling terms
                    h0 = cpt[0, j, e]
                    h1 = cpt[1, j, e]
                    h2 = cpt[2, j, e]
                    h3 = cpt[3, j, e]
                    h4 = cpt[4, j, e]

                    # Constant coupling coefficients
                    m0 = cm[0, i, j, e]
                    m1 = cm[1, i, j, e]
                    m2 = cm[2, i, j, e]

                    # Radial coupling
                    sum_rad_g0 += m0 * (
                        -2.0 * r_delta   * h0
                        -2.5 * sr_delta2 * h2
                        -1.0 * r_delta3  * h4
                    )

                    sum_rad_g1 += m0 * (
                        -0.5 * sr_delta2 * h1
                        -0.5 * r_delta3  * h3
                    )

                    # Translational coupling
                    sum_trn_ng += m1 * (
                         2.0 * sr_delta2 * h0
                        +5.0 * r_delta3  * h2
                    )

                    tmp = (
                        sr_delta2 * h1
                        + r_delta3 * h3
                    )

                    sum_trn_g2 += m1 * tmp
                    sum_trn_g3 += m2 * tmp

                # Correct the uncoupled RHS
                dx[2, i, e] += (
                    sum_rad_g0 * cpf[0, i, e]
                    + sum_rad_g1 * cpf[1, i, e]
                )

                dx[3, i, e] += (
                    sum_trn_ng
                    + sum_trn_g2 * cpf[2, i, e]
                    + sum_trn_g3 * cpf[3, i, e]
                )

    # ----------------------------------------------------
    # ---------------- DENSE MATRIX ASSEMBLY -------------
    # ----------------------------------------------------

    @nb.njit(**COUPLING_KWARGS)
    def assemble_matrix(
            e,
            A,
            cpf,
            cpt,
            cm
        ):
        """
        Assemble the implicit acceleration system:

            A @ v = b

        Unknown ordering:

            v[:UPS]  = radial accelerations
            v[UPS:]  = translational accelerations

        A has shape (2*UPS, 2*UPS).
        """

        for i in range(UPS):
            xi = cpt[7, i, e]
            rD = cpf[0, i, e]
            for j in range(UPS):
                if i == j:

                    # Identity matrix + no self-coupling
                    A[i, j] = 1.0
                    A[i, UPS + j] = 0.0

                    A[UPS + i, j] = 0.0
                    A[UPS + i, UPS + j] = 1.0

                else:

                    xj = cpt[7, j, e]

                    r_delta, sr_delta2, r_delta3 = (
                        distance_terms(xi, xj)
                    )

                    h5 = cpt[5, j, e]
                    h6 = cpt[6, j, e]

                    m0 = cm[0, i, j, e]
                    m1 = cm[1, i, j, e]

                    # C_RR
                    A[i, j] = (
                        rD * m0 * r_delta * h5
                    )

                    # C_RX
                    A[i, UPS + j] = (
                        rD * m0 * 0.5 * sr_delta2 * h6
                    )

                    # C_XR
                    A[UPS + i, j] = (
                        -m1 * sr_delta2 * h5
                    )

                    # C_XX
                    A[UPS + i, UPS + j] = (
                        -m1 * r_delta3 * h6
                    )


    # ----------------------------------------------------
    # ---------------- MATRIX-FREE OPERATOR --------------
    # ----------------------------------------------------
    @nb.njit(**COUPLING_KWARGS)
    def mat_vec_product(
            pending,
            v,
            av,
            operator_args
        ):
        """
        Matrix-free evaluation of:

            av = A @ v

        A = I + C

        v, av : (2, UPS, B)

        Only environments marked as pending
        are evaluated.
        """

        cpf, cpt, cm = operator_args

        B = pending.size

        for i in range(UPS):
            for e in range(B):

                if not pending[e]:
                    continue

                xi = cpt[7, i, e]

                av_rad = 0.0
                av_trn = 0.0

                for j in range(UPS):

                    # No self-coupling
                    if i == j:
                        continue

                    xj = cpt[7, j, e]

                    r_delta, sr_delta2, r_delta3 = distance_terms(xi, xj)

                    # Coupling terms
                    h5 = cpt[5, j, e]
                    h6 = cpt[6, j, e]

                    # Iterated accelerations
                    vr = v[0, j, e]
                    vt = v[1, j, e]

                    # Constant coupling coefficients
                    m0 = cm[0, i, j, e]
                    m1 = cm[1, i, j, e]

                    # Radial contribution
                    av_rad += m0 * (
                        r_delta * h5 * vr
                        + 0.5 * sr_delta2 * h6 * vt
                    )

                    # Translational contribution
                    av_trn += -m1 * (
                        sr_delta2 * h5 * vr
                        + r_delta3 * h6 * vt
                    )

                # Identity + implicit coupling
                av[0, i, e] = (
                    av_rad * cpf[0, i, e]
                    + v[0, i, e]
                )

                av[1, i, e] = (
                    av_trn
                    + v[1, i, e]
                )

    return explicit_coupling, assemble_matrix, mat_vec_product


# --------------------------------------------------------
# ---------------- DENSE SOLVER ADAPTER ------------------
# --------------------------------------------------------

def make_dense_solver(
        UPS,
        assemble_matrix,
        linear_solve
    ):

    M = 2 * UPS

    @nb.njit
    def make_linear_workspace(B):
        """
        One dense matrix and RHS vector per batch.

        The workspace is reused across environments
        and RK stages.
        """

        A = np.empty((M, M), dtype=np.float64)
        b = np.empty(M, dtype=np.float64)

        return A, b

    @nb.njit
    def implicit_coupling(
            active,
            dx,
            cpf,
            cpt,
            cm,
            lin_ws
        ):

        A, b = lin_ws
        B = active.size

        for e in range(B):

            if not active[e]:
                continue

            # Assemble A
            assemble_matrix(
                e,
                A,
                cpf,
                cpt,
                cm
            )

            # Assemble b
            for i in range(UPS):

                b[i] = dx[2, i, e]
                b[UPS + i] = dx[3, i, e]

            # Solve A @ v = b
            linear_solve(A, b)

            # Update accelerations
            for i in range(UPS):

                dx[2, i, e] = b[i]
                dx[3, i, e] = b[UPS + i]

    return implicit_coupling, make_linear_workspace
