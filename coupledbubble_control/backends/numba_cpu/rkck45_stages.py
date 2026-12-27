import numba as nb


def make_stage_op(SD, UPS, coeffs):

    n = len(coeffs)

    b1, b2, b3, b4, b5 = (
        tuple(coeffs) + (0.0,) * (5 - n)
    )

    @nb.njit
    def stage(
            out,
            x, h,
            k1, k2, k3, k4, k5
        ):

        B = x.shape[2]

        for s in range(SD):
            for u in range(UPS):
                for e in range(B):

                    q = b1 * k1[s, u, e]

                    if n >= 2:
                        q += b2 * k2[s, u, e]

                    if n >= 3:
                        q += b3 * k3[s, u, e]

                    if n >= 4:
                        q += b4 * k4[s, u, e]

                    if n >= 5:
                        q += b5 * k5[s, u, e]

                    out[s, u, e] =  x[s, u, e] + h[e] * q

    return stage


def make_finalize(SD, UPS, C, CE):

    c1, c2, c3, c4, c5, c6 = C
    ce1, ce2, ce3, ce4, ce5, ce6 = CE

    @nb.njit
    def finalize(
            out, error,
            x, h,
            k1, k2, k3, k4, k5, k6
        ):

        B = x.shape[2]

        for s in range(SD):
            for u in range(UPS):
                for e in range(B):

                    v1 = k1[s, u, e]
                    v2 = k2[s, u, e]
                    v3 = k3[s, u, e]
                    v4 = k4[s, u, e]
                    v5 = k5[s, u, e]
                    v6 = k6[s, u, e]

                    out[s, u, e] = (
                        x[s, u, e] + h[e] * (
                            c1 * v1
                            + c2 * v2
                            + c3 * v3
                            + c4 * v4
                            + c5 * v5
                            + c6 * v6
                        )
                    )

                    error[s, u, e] = abs(
                        h[e] * (
                            ce1 * v1
                            + ce2 * v2
                            + ce3 * v3
                            + ce4 * v4
                            + ce5 * v5
                            + ce6 * v6
                        )
                    ) + 1.0e-18

    return finalize
