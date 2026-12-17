#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")"
export MAX_JOBS="${MAX_JOBS:-2}"
for ext in simple-knn diff-gabor-rasterization; do
    (cd "submodules/$ext" && python setup.py build_ext --inplace)
done
