#!/usr/bin/env bash
# =====================================================================
#  Configure and build OP4FDD in Release mode, then run the sweeps:
#
#    elliptic_interface_riesz (serial), with Beta_2 = 10, 1e3, 1e5, 1e7, on
#      parameters_elliptic_interface_riesz.prm
#      parameters_elliptic_interface_riesz_ball.prm
#
#    immersed_elasticity_riesz_mpi (MPI), with
#    (lambda immersed, mu immersed) = (20,10), (200,100), (2000,1000), on
#      parameters_immersed_elasticity_riesz.prm
#      parameters_immersed_elasticity_riesz_3d.prm  (3D instantiation, stopping
#                                                    after 4 refinement cycles)
#
#  The files in parameters/ are never modified: every experiment derives its own
#  copy and runs in its own directory
#      results/<executable>/<test case>/<swept value>/
#  which ends up holding parameters.prm, log.txt and the program's output. A new
#  run replaces the directory of the same experiment from an earlier one.
#  results/summary.txt collects the final iteration table of every experiment.
#
#  Usage:   ./compile_and_run_experiments.sh
#
#  Everything below can be overridden from the environment:
#    DEAL_II_DIR   where to find deal.II, if CMake does not find it by itself
#    BUILD_DIR     build directory                         (default: ./build)
#    RESULTS_DIR   results directory                       (default: ./results)
#    N_JOBS        number of build jobs                    (default: 4)
#    N_RANKS       MPI ranks of immersed_elasticity_riesz_mpi  (default: 4)
#    MPIEXEC       MPI launcher (default: the one found by CMake, which belongs
#                  to the MPI library deal.II was built with)
#    N_CYCLES      overrides "Refinemented cycles" of all the experiments, e.g.
#                  N_CYCLES=2 for a quick test  (default: 4 for the 3D elasticity
#                  experiments, and the values of the parameter files otherwise)
# =====================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-$SCRIPT_DIR/build}"
RESULTS_DIR="${RESULTS_DIR:-$SCRIPT_DIR/results}"
N_JOBS="${N_JOBS:-4}"
N_RANKS="${N_RANKS:-4}"
N_CYCLES="${N_CYCLES:-}"

# One BLAS thread per MPI rank, otherwise MUMPS oversubscribes the machine.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

BETA_2_VALUES=(10 1e3 1e5 1e7)
LAME_PAIRS=("20 10" "200 100" "2000 1000")

# The 3D elasticity experiments stop after this many refinement cycles.
N_CYCLES_ELASTICITY_3D=4

# ---------------------------------------------------------------------------
# Configure and compile.
# ---------------------------------------------------------------------------
cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j "$N_JOBS"

MPIEXEC="${MPIEXEC:-$(sed -n 's/^OP4FDD_MPIEXEC:[A-Z]*=//p' "$BUILD_DIR/CMakeCache.txt")}"
read -r -a LAUNCHER <<< "$MPIEXEC"
if [[ "$N_RANKS" -gt 1 && ${#LAUNCHER[@]} -eq 0 ]]; then
  echo "ERROR: no MPI launcher found. Set MPIEXEC=/path/to/mpirun, or N_RANKS=1." >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------

# set_parameter <file> <name> <value>: overwrite one entry of a parameter file.
set_parameter () {
  local file="$1" name="$2" value="$3"
  if ! grep -qE "^[[:space:]]*set[[:space:]]+${name}[[:space:]]*=" "$file"; then
    echo "ERROR: there is no parameter '${name}' in ${file}" >&2
    exit 1
  fi
  sed -E "s|^([[:space:]]*set[[:space:]]+${name}[[:space:]]*=).*|\1 ${value}|" \
    "$file" > "$file.tmp"
  mv "$file.tmp" "$file"
}

# The last iteration table printed in a log, which holds all the cycles.
final_table () {
  awk '/^\| *cells /  { n = 0; inside = 1 }
       inside && /^\|/ { table[n++] = $0; next }
                       { inside = 0 }
       END             { for (i = 0; i < n; ++i) print table[i] }' "$1"
}

N_TOTAL=14
N_DONE=0
FAILED=()
SUMMARY="$RESULTS_DIR/summary.txt"

# run_experiment <executable> <test case> <tag> <parameter file> <dim> <ranks> \
#                <name=value>...
run_experiment () {
  local executable="$1" test_case="$2" tag="$3" prm="$4" dim="$5" ranks="$6"
  shift 6
  local dir="$RESULTS_DIR/$executable/$test_case/$tag"
  N_DONE=$((N_DONE + 1))

  rm -rf "$dir"
  mkdir -p "$dir"
  cp "$SCRIPT_DIR/parameters/$prm" "$dir/parameters.prm"
  local assignment
  for assignment in "$@"; do
    set_parameter "$dir/parameters.prm" "${assignment%%=*}" "${assignment#*=}"
  done
  if [[ -n "$N_CYCLES" ]]; then
    set_parameter "$dir/parameters.prm" "Refinemented cycles" "$N_CYCLES"
  fi

  local command=("$BUILD_DIR/$executable" parameters.prm)
  if [[ "$dim" -eq 3 ]]; then
    command+=(3)
  fi
  if [[ "$ranks" -gt 1 ]]; then
    command=("${LAUNCHER[@]}" -np "$ranks" "${command[@]}")
  fi

  local status=ok start=$SECONDS
  echo "[$N_DONE/$N_TOTAL] $executable $test_case $tag ($ranks rank(s)) ..."
  if ! (cd "$dir" && "${command[@]}" > log.txt 2>&1); then
    status="FAILED, see $dir/log.txt"
  elif [[ "$ranks" -gt 1 ]] &&
       ! grep -q "Running with $ranks MPI rank(s)" "$dir/log.txt"; then
    # A launcher from another MPI installation starts independent serial runs.
    status="FAILED, it did not run on $ranks ranks: check MPIEXEC"
  fi
  [[ "$status" == ok ]] || FAILED+=("$executable $test_case $tag: $status")

  local iterations
  iterations="$(final_table "$dir/log.txt" | tail -n +2 |
                awk -F'|' '{ gsub(/ /, "", $(NF-1)); printf "%s ", $(NF-1) }')"
  echo "        $status, $((SECONDS - start)) s, iterations per cycle: ${iterations:-none}"

  {
    echo "== $executable  $test_case  $tag  ($status)"
    final_table "$dir/log.txt"
    echo
  } >> "$SUMMARY"
}

# ---------------------------------------------------------------------------
# The sweeps.
# ---------------------------------------------------------------------------
mkdir -p "$RESULTS_DIR"
: > "$SUMMARY"

for beta_2 in "${BETA_2_VALUES[@]}"; do
  run_experiment elliptic_interface_riesz square "beta_2_$beta_2" \
    parameters_elliptic_interface_riesz.prm 2 1 "Beta_2=$beta_2"
done

for beta_2 in "${BETA_2_VALUES[@]}"; do
  run_experiment elliptic_interface_riesz ball "beta_2_$beta_2" \
    parameters_elliptic_interface_riesz_ball.prm 2 1 "Beta_2=$beta_2"
done

for pair in "${LAME_PAIRS[@]}"; do
  read -r lambda mu <<< "$pair"
  run_experiment immersed_elasticity_riesz_mpi 2d "lambda_${lambda}_mu_${mu}" \
    parameters_immersed_elasticity_riesz.prm 2 "$N_RANKS" \
    "lambda immersed=$lambda" "mu immersed=$mu"
done

for pair in "${LAME_PAIRS[@]}"; do
  read -r lambda mu <<< "$pair"
  run_experiment immersed_elasticity_riesz_mpi 3d "lambda_${lambda}_mu_${mu}" \
    parameters_immersed_elasticity_riesz_3d.prm 3 "$N_RANKS" \
    "lambda immersed=$lambda" "mu immersed=$mu" \
    "Refinemented cycles=$N_CYCLES_ELASTICITY_3D"
done

echo
echo "Results are in $RESULTS_DIR, and the iteration tables in $SUMMARY"
if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "${#FAILED[@]} experiment(s) failed:" >&2
  printf '  %s\n' "${FAILED[@]}" >&2
  exit 1
fi
