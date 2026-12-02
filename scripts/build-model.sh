#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
out=$(realpath -m "${1:-$repo/models/online/reliability_gray_normalized_fp16_sigmoid3.rknn}")
mkdir -p "$(dirname "$out")"
export RKNN_V2_AVGPOOL_HSPLIT_EXPERIMENT=1 RKNN_V2_XFEAT_FP16_SIGMOID_MC=1
"${RKNN_PYTHON:-python3}" "$repo/deploy/online/convert_reliability_rknn.py" \
    --onnx "$repo/models/online/reliability_gray_normalized.onnx" \
    --input-name gray_normalized --toolkit-version 2.5.1 \
    --compiler-control-file "$repo/deploy/rknn/legacy_r_sigmoid_lut.json" --out "$out"
