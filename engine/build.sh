#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

cmake -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_VERSION=6.17.0 \
    -DCMAKE_BUILD_TYPE=Release \
    -S "${SCRIPT_DIR}" -B "${BUILD_DIR}"

cmake --build "${BUILD_DIR}" -j8
ctest --test-dir "${BUILD_DIR}" --output-on-failure
