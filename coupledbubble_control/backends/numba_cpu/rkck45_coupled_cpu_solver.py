from __future__ import annotations
import numpy as np
import numba as nb
import time

import matplotlib.pyplot as plt

def solver(
    kernel,     #numba.njit(...)
    d_buffers,
    model_spec,
    execution_spec,
    solver_spec,
    max_steps: int,
    kernel_steps: int = 2048,
    benchmark: bool = False,
    debug: bool = False
):
    pass