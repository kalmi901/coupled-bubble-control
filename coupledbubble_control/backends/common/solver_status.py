#  Solver Status
ACTIVE              = 0             # The solver is currently stepping, end time not yet reached.
SUCCESS             = 1             # The integration reached the requested end time successfully.
EVENT_TERMINAL      = 2             # A user-defined event triggered a stop before reaching the end time.
MAX_STEPS_REACHED   = -1            # The solver reached the maximum number of allowed steps.
STEP_SIZE_LIMIT     = -2            # Step size became too small to maintain precision (e.g., Stiffness issues)
CONVERGENCE_FAILURE = -3            # Step size became too small due to linalg iteration failures
SINGULARITY_OR_NAN  = -4            # The actual state or timestep returned NaN or Inf (Numerical instability)