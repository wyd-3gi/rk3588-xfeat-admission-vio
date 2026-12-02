#!/usr/bin/env bash
set -euo pipefail
out=$1
shift
exec 9>"${SVIO_CLOCK_LOCK:-/tmp/rk3588-xfeat-clocks.lock}"
flock -n 9
sample() {
  local gpio timestamp unused
  local -a values=()
  read -r timestamp unused </proc/uptime
  for gpio in /sys/devices/system/cpu/cpufreq/policy{0,4,6}; do
    local governor target actual
    read -r governor < "$gpio/scaling_governor"
    read -r target < "$gpio/scaling_setspeed"
    read -r actual < "$gpio/scaling_cur_freq"
    values+=("$governor" "$target" "$actual")
  done
  for gpio in /sys/class/devfreq/{fdab0000.npu,dmc}; do
    local governor target actual
    read -r governor < "$gpio/governor"
    read -r target < "$gpio/userspace/set_freq"
    read -r actual < "$gpio/cur_freq"
    values+=("$governor" "$target" "$actual")
  done
  local IFS=,
  printf '%s,%s\n' "$timestamp" "${values[*]}" >> "$out"
}
printf '%s\n' 'uptime_s,a55_governor,a55_target_khz,a55_actual_khz,a76a_governor,a76a_target_khz,a76a_actual_khz,a76b_governor,a76b_target_khz,a76b_actual_khz,npu_governor,npu_target_hz,npu_actual_hz,ddr_governor,ddr_target_hz,ddr_actual_hz' > "$out"
sample
(
  exec 9>&-
  taskset -pc 3 "$BASHPID" >/dev/null
  while true; do sample; sleep 2; done
) &
monitor=$!
cleanup() {
  kill "$monitor" 2>/dev/null || true
  wait "$monitor" 2>/dev/null || true
  sample
}
trap cleanup EXIT
"$@" 9>&-
