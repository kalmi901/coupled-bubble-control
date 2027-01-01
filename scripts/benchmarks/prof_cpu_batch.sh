#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# ------------------------------------------------------------
# MEASUREMENT SETTINGS
# ------------------------------------------------------------

SCENE_LIST=(
    "2B_TYPICAL"
    "3B_TYPICAL"
    "4B_TYPICAL"
)

NUM_ENVS_LIST=(
    # 128
    # 512
    # 1024
    2048 
    4096
    8192
    16384
)

BATCH_SIZE_LIST=(
    32
    64
    128
    # 256
    # 512
    # 1024
)

THREAD_COUNT_LIST=(
    # 1
    # 2
    # 4
    8
)

SEED_LIST=(
    11
    42
    55
)

VARIANT_LIST=(
    "batched"
    "batched_fused"
)

LIN_SOLVER_LIST=(
    "dense_gauss"
    "matrix_free"
)

WARMUP_STEPS=1
MEAS_NUM_STEPS=3

MAX_KERNEL_STEPS=1000000

# ------------------------------------------------------------
# SCRIPT SETTINGS
# ------------------------------------------------------------

PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT="cpu_batch_prof.py"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
SAVE_FILE_NAME="CPU_BATCH_SWEEP_${TIMESTAMP}.csv"

export PYTHONIOENCODING=UTF-8

# ------------------------------------------------------------
# RUN MEASUREMENTS
# ------------------------------------------------------------

for SCENE_ID in "${SCENE_LIST[@]}"; do
    for NUM_ENVS in "${NUM_ENVS_LIST[@]}"; do
        for SEED in "${SEED_LIST[@]}"; do
            for VARIANT in "${VARIANT_LIST[@]}"; do
                for LIN_SOLVER in "${LIN_SOLVER_LIST[@]}"; do

                    echo ""
                    echo "=============================================="
                    echo "Scene:       ${SCENE_ID}"
                    echo "Num systems: ${NUM_ENVS}"
                    echo "Seed:        ${SEED}"
                    echo "Variant:     ${VARIANT}"
                    echo "Lin solver:  ${LIN_SOLVER}"
                    echo "=============================================="

                    "$PYTHON_BIN" -X utf8 "$SCRIPT" \
                        --scene-id "$SCENE_ID" \
                        --num-systems "$NUM_ENVS" \
                        --seed "$SEED" \
                        --variant "$VARIANT" \
                        --lin-solver "$LIN_SOLVER" \
                        --batch-sizes "${BATCH_SIZE_LIST[@]}" \
                        --thread-counts "${THREAD_COUNT_LIST[@]}" \
                        --no-include-full-batch \
                        --warm-up-steps "$WARMUP_STEPS" \
                        --measured-steps "$MEAS_NUM_STEPS" \
                        --max-kernel-steps "$MAX_KERNEL_STEPS" \
                        --save-file-name "$SAVE_FILE_NAME"

                done
            done
        done
    done
done

echo ""
echo "=============================================="
echo "All benchmarks completed."
echo "Output filename: ${SAVE_FILE_NAME}"
echo "=============================================="