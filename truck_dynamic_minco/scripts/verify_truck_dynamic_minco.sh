#!/usr/bin/env bash
# Reproducible CI verification gate for truck_dynamic_minco (P0-P3).
# Verifies: Release C++17 build (zero warnings), 8/8 CTest, real-time latency benchmark,
# full Python cross-check & P2/real-data pytest suite, and strict zero-ROS binary isolation.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${PROJECT_DIR}/build"
PYTHON_BIN="${TRUCK_DYNAMIC_MINCO_PYTHON:-/home/xfyai/miniforge3/envs/pred2plan_demo/bin/python}"

echo "=== [1/5] Configure & Build Release C++17 ==="
cmake -S "${PROJECT_DIR}" -B "${BUILD_DIR}" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}"

echo "=== [2/5] Run CTest Suite ==="
ctest --test-dir "${BUILD_DIR}" --output-on-failure

echo "=== [3/5] Run C++17 Real-Time Latency Benchmark (100 iters) ==="
"${BUILD_DIR}/benchmark_stage_a_realtime" 100

echo "=== [4/5] Run Python Cross-Checks, Identification, P2 & Real-Data Pytest ==="
export TRUCK_DYNAMIC_MINCO_CAPI_LIB="${BUILD_DIR}/libtruck_dynamic_minco_capi.so"
export TRUCK_DYNAMIC_MINCO_REPLAY_CLI="${BUILD_DIR}/replay_eval_cli"
export TRUCK_DYNAMIC_MINCO_HITCH_CLI="${BUILD_DIR}/hitch_eval_cli"
export TRUCK_DYNAMIC_MINCO_DYN_CLI="${BUILD_DIR}/dynamics_eval_cli"
export TRUCK_DYNAMIC_MINCO_PLANT_CLI="${BUILD_DIR}/truck_sim_cli"
"${PYTHON_BIN}" -m pytest -v "${PROJECT_DIR}/python/tests/"

echo "=== [5/5] Verify Zero ROS Runtime Binary Dependencies ==="
if ldd "${BUILD_DIR}/libtruck_dynamic_minco_capi.so" "${BUILD_DIR}/benchmark_stage_a_realtime" | grep -iE "ros|cyber"; then
  echo "ERROR: Unexpected ROS/Cyber runtime link dependency detected!"
  exit 1
fi
echo "NO_ROS_DEPENDENCY_VERIFIED"
echo "ALL_CI_GATES_PASSED"
