#!/usr/bin/env bash
# Apply the reference RK3588 profile until changed or until reboot.
set -euo pipefail
cpu=/sys/devices/system/cpu/cpufreq
dev=/sys/class/devfreq
cpu_nodes=("$cpu/policy0" "$cpu/policy4" "$cpu/policy6")
cpu_rates=(1800000 2256000 2304000)
dev_nodes=("$dev/fdab0000.npu" "$dev/dmc")
dev_rates=(1000000000 2112000000)
for i in "${!cpu_nodes[@]}"; do
    grep -qw "${cpu_rates[i]}" "${cpu_nodes[i]}/scaling_available_frequencies"
    grep -qw userspace "${cpu_nodes[i]}/scaling_available_governors"
done
for i in "${!dev_nodes[@]}"; do
    grep -qw "${dev_rates[i]}" "${dev_nodes[i]}/available_frequencies"
    grep -qw userspace "${dev_nodes[i]}/available_governors"
done
for i in {0..7}; do
    printf '1\n' > "/sys/devices/system/cpu/cpu$i/cpuidle/state1/disable"
done
for i in "${!cpu_nodes[@]}"; do
    printf 'userspace\n' > "${cpu_nodes[i]}/scaling_governor"
    printf '%s\n' "${cpu_rates[i]}" > "${cpu_nodes[i]}/scaling_setspeed"
    [[ $(<"${cpu_nodes[i]}/scaling_cur_freq") == "${cpu_rates[i]}" ]]
done
for i in "${!dev_nodes[@]}"; do
    printf 'userspace\n' > "${dev_nodes[i]}/governor"
    printf '%s\n' "${dev_rates[i]}" > "${dev_nodes[i]}/userspace/set_freq"
    [[ $(<"${dev_nodes[i]}/cur_freq") == "${dev_rates[i]}" ]]
done
