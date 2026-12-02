#!/usr/bin/env bash
set -eo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
ws=$(realpath -m "${1:-$repo/.catkin}")
sdk=$(realpath -m "${RKNN_ROOT:-$repo/vendor/rknn}")
runtime="$sdk/lib/librknnrt.so"
if [[ -z ${RKNN_ROOT:-} && -r "$repo/2.5.1/linux/aarch64/librknnrt.so" ]]; then
    runtime="$repo/2.5.1/linux/aarch64/librknnrt.so"
fi
ros=${ROS_SETUP:-/opt/ros/noetic/setup.bash}
[[ $(uname -m) == aarch64 ]] || { echo 'Run this in an aarch64 Ubuntu 20.04 / ROS Noetic environment.' >&2; exit 2; }
[[ -r "$sdk/include/rknn_api.h" && -r "$runtime" ]] || {
    echo "Missing RKNN SDK input. Expected header: $sdk/include/rknn_api.h; runtime: $runtime." >&2
    exit 2
}
source "$ros"
set -u
mkdir -p "$ws/src"
source_link="$ws/src/rk3588_xfeat_vio"
if [[ ! -e "$source_link" && ! -L "$source_link" ]]; then
    ln -s "$repo" "$source_link"
fi
[[ "$(realpath "$source_link")" == "$repo" ]] || {
    echo "Unexpected source workspace link: $source_link" >&2
    exit 2
}
cd "$ws"
catkin_make -j"${BUILD_JOBS:-2}" -DCMAKE_BUILD_TYPE=Release \
    '-DCMAKE_CXX_FLAGS=-mcpu=cortex-a76 -g0' '-DCMAKE_C_FLAGS=-mcpu=cortex-a76' \
    '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG' '-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG' \
    -DSVIO_XFEAT_RKNN=ON -DRKNN_INCLUDE_DIR="$sdk/include" -DRKNN_LIBRARY="$runtime" \
    -DWITH_OPENGV=OFF -DCATKIN_ENABLE_TESTING=OFF -DBUILD_SHARED_LIBS=ON \
    --make-args svio_syn_node
test -x "$ws/devel/lib/svio/svio_syn_node"
