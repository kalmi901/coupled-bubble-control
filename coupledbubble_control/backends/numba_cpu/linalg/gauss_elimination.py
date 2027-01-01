from __future__ import annotations

import numpy as np
import numba as nb


@nb.njit(fastmath=False, error_model="numpy")
def solve_inplace(A, b):
    """
    Solve A @ v = b using Gaussian elimination
    with partial pivoting.

    Parameters
    ----------
    A : ndarray, shape (M, M)
        Coefficient matrix.

    b : ndarray, shape (M,)
        Right-hand side vector.

    On return
    ---------
    A contains the upper triangular matrix.
    b contains the solution vector.

    Both input arrays are modified in-place.

    If the linear system cannot be solved,
    b is filled with NaN values.
    """

    M = b.size

    # ----------------------------------------------------
    # ---------------- INPUT VALIDATION ------------------
    # ----------------------------------------------------

    for i in range(M):
        if not np.isfinite(b[i]):
            b[:] = np.nan
            return

        for j in range(M):
            if not np.isfinite(A[i, j]):
                b[:] = np.nan
                return

    # ----------------------------------------------------
    # ---------------- FORWARD ELIMINATION ---------------
    # ----------------------------------------------------

    for k in range(M):

        # -- Partial pivoting --
        pivot = k
        pivot_abs = abs(A[k, k])

        for i in range(k + 1, M):
            value = abs(A[i, k])
            if value > pivot_abs:
                pivot_abs = value
                pivot = i

        # Singular or invalid pivot
        if pivot_abs == 0.0 or not np.isfinite(pivot_abs):
            b[:] = np.nan
            return

        # -- Row permutation --
        if pivot != k:
            for j in range(k, M):
                tmp = A[k, j]
                A[k, j] = A[pivot, j]
                A[pivot, j] = tmp

            tmp = b[k]
            b[k] = b[pivot]
            b[pivot] = tmp

        # -- Elimination --
        for i in range(k + 1, M):
            factor = A[i, k] / A[k, k]
            A[i, k] = 0.0
            for j in range(k + 1, M):
                A[i, j] -= factor * A[k, j]
            b[i] -= factor * b[k]

    # ----------------------------------------------------
    # ---------------- BACK SUBSTITUTION -----------------
    # ----------------------------------------------------

    for i in range(M - 1, -1, -1):
        value = b[i]
        for j in range(i + 1, M):
            value -= A[i, j] * b[j]
        b[i] = value / A[i, i]
        if not np.isfinite(b[i]):
            b[:] = np.nan
            return
