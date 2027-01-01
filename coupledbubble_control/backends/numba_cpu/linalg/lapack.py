from __future__ import annotations

import numpy as np
import numba as nb


@nb.njit
def solve_inplace(A, b):
    """
    Solve A @ v = b using LAPACK.

    Parameters
    ----------
    A : ndarray, shape (M, M)
        Coefficient matrix.

    b : ndarray, shape (M,)
        Right-hand side vector.

    On return
    ---------
    b contains the solution vector.

    If the linear system cannot be solved,
    b is filled with NaN values.
    """

    try:
        solution = np.linalg.solve(A, b)
        b[:] = solution

    except Exception:
        b[:] = np.nan