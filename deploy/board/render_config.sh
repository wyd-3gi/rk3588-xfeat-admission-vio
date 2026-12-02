#!/usr/bin/env bash
# render_config.sh BASE_YAML OUT_YAML OUTPUT_PATH
#
# Rewrites output_path. With SVIO_MAX_SOLVER_ITERATIONS set, also overrides
# the existing max_num_iterations scalar. All other lines are preserved.
set -euo pipefail

base=${1:?usage: render_config.sh BASE_YAML OUT_YAML OUTPUT_PATH}
out=${2:?usage: render_config.sh BASE_YAML OUT_YAML OUTPUT_PATH}
newpath=${3:?usage: render_config.sh BASE_YAML OUT_YAML OUTPUT_PATH}

[[ -f "$base" ]] || { echo "render_config: missing base config: $base" >&2; exit 2; }
iterations=${SVIO_MAX_SOLVER_ITERATIONS:-}
if [[ -n "$iterations" && ! "$iterations" =~ ^[1-9][0-9]{0,8}$ ]]; then
  echo "render_config: SVIO_MAX_SOLVER_ITERATIONS must be a positive integer" >&2
  exit 2
fi
newpath=${newpath%/}
mkdir -p "$(dirname "$out")"
temporary=$(mktemp "${out}.XXXXXX")
trap 'rm -f -- "$temporary"' EXIT

# Pass the path through the environment to avoid awk interpreting backslashes
# in the value as escape sequences during assignment.
NEWPATH="$newpath" ITERATIONS="$iterations" awk '
  BEGIN { p = ENVIRON["NEWPATH"]; iterations = ENVIRON["ITERATIONS"] }
  /^[[:space:]]*output_path[[:space:]]*:/ {
    paths++
    printf "output_path: \"%s\"\n", p
    next
  }
  iterations != "" && /^[[:space:]]*max_num_iterations[[:space:]]*:/ {
    limits++
    if (match($0, /:[[:space:]]*[0-9]+/)) {
      suffix = substr($0, RSTART + RLENGTH)
      if (suffix ~ /^[[:space:]]*(#.*)?$/) {
        printf "%s: %s%s\n", substr($0, 1, RSTART - 1), iterations, suffix
        next
      }
    }
    invalid_limit = 1
  }
  { print }
  END {
    if (!paths) printf "output_path: \"%s\"\n", p
    if (paths > 1) {
      print "render_config: multiple output_path entries" > "/dev/stderr"
      exit 2
    }
    if (iterations != "" && (limits != 1 || invalid_limit)) {
      print "render_config: expected one integer max_num_iterations entry" > "/dev/stderr"
      exit 2
    }
  }
' "$base" > "$temporary"
mv -- "$temporary" "$out"
echo "render_config: $out  (output_path=$newpath)"
