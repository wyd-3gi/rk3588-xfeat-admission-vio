#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
seq=${1:?usage: benchmark.sh light1|light6|motion2 SENSOR_PACED_BAG OUTPUT_DIR [PORT]}
bag=$(realpath "${2:?sensor-paced ROS1 bag}")
out=$(realpath -m "${3:?new output directory}")
port=${4:-19580}
case "$seq" in
    light1) frames=2875; rows=939; age=250 ;;
    light6) frames=3121; rows=1030; age=450 ;;
    motion2) frames=3558; rows=1165; age=250 ;;
    *) echo "Unknown benchmark sequence: $seq" >&2; exit 2 ;;
esac
ws=$(realpath -m "${SVIO_WS:-$repo/.catkin}")
sdk=$(realpath -m "${RKNN_ROOT:-$repo/vendor/rknn}")
runtime_dir="$sdk/lib"
if [[ -z ${RKNN_ROOT:-} && -r "$repo/2.5.1/linux/aarch64/librknnrt.so" ]]; then
    runtime_dir="$repo/2.5.1/linux/aarch64"
fi
if [[ ! -r "$runtime_dir/librknnrt.so" ]]; then
    echo "Missing aarch64 librknnrt.so under $runtime_dir." >&2
    exit 2
fi
mkdir "$out"
export SVIO_WS="$ws" LD_LIBRARY_PATH="$runtime_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SVIO_ACCURACY_NODE="$ws/devel/lib/svio/svio_syn_node"
export SVIO_ONLINE_MODEL="${SVIO_ONLINE_MODEL:-$repo/models/online/reliability_gray_normalized_fp16_sigmoid3.rknn}"
export SVIO_BASE_CONFIG="$repo/config/rk3588.yaml"
export SVIO_ONLINE_KHEAD="$repo/models/online/keypoint_head_fp32.bin"
sha256sum "$runtime_dir/librknnrt.so" "$SVIO_ONLINE_MODEL" "$SVIO_ONLINE_KHEAD" "$SVIO_BASE_CONFIG" > "$out/inputs.sha256"
export SVIO_ONLINE_R_INPUT=cpu_rknn_compatible_native_fp16 SVIO_ONLINE_CORES=0_1_2
export SVIO_REALTIME_TRIM=debug-only SVIO_PLAY_RATE=1.0 SVIO_NODE_WARMUP=3
export SVIO_DRAIN_STABLE=4 SVIO_DRAIN_MAX=30 SVIO_EST_CORES=4-7 SVIO_IO_CORES=0-3
export SVIO_EXPECT_FRAMES="$frames" SVIO_EXPECT_ROWS="$rows"
export SVIO_ENV_EXTRA="SVIO_SOLVER_STRATEGY=dogleg SVIO_MAX_SOLVER_ITERATIONS=12 SVIO_SOLVER_STEADY_ITERATIONS=6 SVIO_FAST_VISUAL_SPARSE_DEPTH=1 SVIO_PREDICTOR_AGE_EXPERIMENT=$age"
export SVIO_SOLVER_PROFILE_CSV="$out/solver.csv"
bash "$repo/deploy/board/observe_clocks.sh" "$out/clocks.csv" \
    bash "$repo/deploy/board/replay_online.sh" "$seq" online "$port" "$bag" '' "$out"
python3 "$repo/deploy/online/audit_fixed_visual.py" "$out" > "$out/fixed_visual_audit.json"
python3 - "$out/clocks.csv" <<'PY'
import csv
import sys
expected = ("userspace", "1800000", "1800000", "userspace", "2256000", "2256000",
            "userspace", "2304000", "2304000", "userspace", "1000000000", "1000000000",
            "userspace", "2112000000", "2112000000")
with open(sys.argv[1]) as handle:
    reader = csv.reader(handle)
    next(reader)
    samples = [tuple(row[1:]) for row in reader]
if len(samples) < 2 or any(sample != expected for sample in samples):
    raise SystemExit("Clock samples differ from the reference profile. See clocks.csv.")
print(f"Verified {len(samples)} clock samples")
PY
