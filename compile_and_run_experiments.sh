#!/usr/bin/env bash
# =====================================================================
#  Configure and build OP4FDD in Release mode, then run the experiments:
#
#    elliptic_interface_riesz (serial), square and ball inclusions, with
#      Beta_2 = 10, 1e3, 1e5, 1e7
#
#    immersed_elasticity_riesz_mpi (MPI), 2D and 3D, with
#      (lambda immersed, mu immersed) = (20,10), (200,100), (2000,1000),
#                                       (20000,10000)
#      The 3D ones run 5 refinement cycles, and never more.
#
#  The experiments are fixed. Each one reads its parameters from
#      experiments/<executable>_<test case>.prm
#  and the script only changes the swept parameters above, and the
#  refinement cycles of the 3D elasticity experiments. The files in
#  parameters/ are there to experiment with, and do not affect this script.
#  results/summary.txt records the commit, and flags local changes to
#  experiments/.
#
#  Each experiment runs in its own directory
#      results/<executable>/<test case>/<swept value>/
#  which ends up holding parameters.prm, log.txt and the program's output. A
#  new run replaces the directory of the same experiment from an earlier one.
#  While an experiment runs, the script reports each refinement cycle: its
#  DoFs when it starts, then its iterations and wall time when it is solved.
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
#    N_CYCLES      overrides "Refinemented cycles" of all the experiments, for a
#                  quick test (e.g. N_CYCLES=2). The results are then not those
#                  of the paper, and the summary says so. The 3D elasticity
#                  experiments still run at most 5 cycles.
# =====================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENTS_DIR="$SCRIPT_DIR/experiments"
BUILD_DIR="${BUILD_DIR:-$SCRIPT_DIR/build}"
RESULTS_DIR="${RESULTS_DIR:-$SCRIPT_DIR/results}"
N_JOBS="${N_JOBS:-4}"
N_RANKS="${N_RANKS:-4}"
N_CYCLES="${N_CYCLES:-}"

# One BLAS thread per MPI rank, otherwise MUMPS oversubscribes the machine.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

BETA_2_VALUES=(10 1e3 1e5 1e7)
LAME_PAIRS=("20 10" "200 100" "2000 1000" "20000 10000")

# Refinement cycles of the 3D elasticity experiments: N_CYCLES can lower them,
# but not raise them.
MAX_CYCLES_3D=5
CYCLES_3D=$MAX_CYCLES_3D
if [[ -n "$N_CYCLES" && "$N_CYCLES" -lt "$MAX_CYCLES_3D" ]]; then
  CYCLES_3D=$N_CYCLES
fi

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

# print_box <line>...: print the lines in a box of stars, like CMakeLists.txt.
print_box () {
  local border line
  border="$(printf '%78s' '' | tr ' ' '*')"
  echo "$border"
  printf '*%76s*\n' ''
  for line in "$@"; do
    printf '*   %-72s *\n' "$line"
  done
  printf '*%76s*\n' ''
  echo "$border"
}

# The last iteration table printed in a log, which holds all the cycles.
final_table () {
  awk '/^\| *cells /  { n = 0; inside = 1 }
       inside && /^\|/ { table[n++] = $0; next }
                       { inside = 0 }
       END             { for (i = 0; i < n; ++i) print table[i] }' "$1"
}

# show_progress: read the output of an experiment while it is written, and
# report each refinement cycle: its DoFs when it starts, then its iterations
# and wall time when it is solved.
show_progress () {
  local line cycle=? n_bg=? cycle_start=$SECONDS open=false
  while IFS= read -r line; do
    case "$line" in
      *"Refinement cycle: "*)
        cycle="${line##*Refinement cycle: }"
        cycle_start=$SECONDS ;;
      *"N DoF background: "*)
        n_bg="${line##*N DoF background: }" ;;
      *"N DoF immersed: "*)
        printf '        cycle %s: %9s + %7s DoFs, ' \
          "$cycle" "$n_bg" "${line##*N DoF immersed: }"
        open=true ;;
      *"Solved in "*)
        line="${line##*Solved in }"
        "$open" || printf '        cycle %s: ' "$cycle"
        printf '%4s iterations, %5d s\n' "${line%% *}" $((SECONDS - cycle_start))
        open=false ;;
    esac
  done
  if "$open"; then
    echo "not solved"
  fi
}

N_TOTAL=$((2 * ${#BETA_2_VALUES[@]} + 2 * ${#LAME_PAIRS[@]}))
N_DONE=0
FAILED=()
SUMMARY="$RESULTS_DIR/summary.txt"

# run_experiment <executable> <test case> <tag> <dim> <ranks> <name=value>...
run_experiment () {
  local executable="$1" test_case="$2" tag="$3" dim="$4" ranks="$5"
  shift 5
  local dir="$RESULTS_DIR/$executable/$test_case/$tag"
  N_DONE=$((N_DONE + 1))

  rm -rf "$dir"
  mkdir -p "$dir"
  cp "$EXPERIMENTS_DIR/${executable}_${test_case}.prm" "$dir/parameters.prm"
  if [[ -n "$N_CYCLES" ]]; then
    set_parameter "$dir/parameters.prm" "Refinemented cycles" "$N_CYCLES"
  fi
  # The assignments come after N_CYCLES, so that they take precedence over it.
  local assignment
  for assignment in "$@"; do
    set_parameter "$dir/parameters.prm" "${assignment%%=*}" "${assignment#*=}"
  done

  local command=("$BUILD_DIR/$executable" parameters.prm)
  if [[ "$dim" -eq 3 ]]; then
    command+=(3)
  fi
  if [[ "$ranks" -gt 1 ]]; then
    command=("${LAUNCHER[@]}" -np "$ranks" "${command[@]}")
  fi

  local status=ok start=$SECONDS exit_code=0
  echo "[$N_DONE/$N_TOTAL] $executable $test_case $tag ($ranks rank(s))"
  # tee writes the log while the program runs, and show_progress reports on it.
  (cd "$dir" && "${command[@]}") 2>&1 | tee "$dir/log.txt" | show_progress ||
    exit_code=$?
  if [[ "$exit_code" -ne 0 ]]; then
    status="FAILED, see $dir/log.txt"
  elif [[ "$ranks" -gt 1 ]] &&
       ! grep -q "Running with $ranks MPI rank(s)" "$dir/log.txt"; then
    # A launcher from another MPI installation starts independent serial runs.
    status="FAILED, it did not run on $ranks ranks: check MPIEXEC"
  fi
  [[ "$status" == ok ]] || FAILED+=("$executable $test_case $tag: $status")

  # The "Outer iterations" column of the table, found by its header: it is the
  # last column of the elasticity tables, but not of the scalar ones, which
  # end with the setup time of the preconditioner.
  local iterations
  iterations="$(final_table "$dir/log.txt" |
                awk -F'|' 'NR == 1 { for (i = 1; i <= NF; ++i)
                                       if ($i ~ /Outer iterations/) col = i
                                     next }
                           col     { gsub(/ /, "", $col); printf "%s ", $col }')"
  echo "        $status, $((SECONDS - start)) s, iterations per cycle: ${iterations:-none}"

  {
    echo "== $executable  $test_case  $tag  ($status)"
    final_table "$dir/log.txt"
    echo
  } >> "$SUMMARY"
}

# The reference experiments are the committed files in experiments/.
if ! git -C "$SCRIPT_DIR" rev-parse --is-inside-work-tree > /dev/null 2>&1; then
  ORIGIN="experiments/ (not a git checkout, local changes cannot be detected)"
else
  COMMIT="$(git -C "$SCRIPT_DIR" rev-parse --short HEAD 2> /dev/null || echo unknown)"
  if [[ -n "$(git -C "$SCRIPT_DIR" status --porcelain -- experiments)" ]]; then
    ORIGIN="WARNING: experiments/ differs from commit $COMMIT"
  else
    ORIGIN="experiments/ as in commit $COMMIT"
  fi
fi

# ---------------------------------------------------------------------------
# The sweeps.
# ---------------------------------------------------------------------------
# cycles_of <experiment>: the refinement cycles it runs, N_CYCLES or its file's.
cycles_of () {
  if [[ -n "$N_CYCLES" ]]; then
    echo "$N_CYCLES"
  else
    sed -nE 's/^[[:space:]]*set[[:space:]]+Refinemented cycles[[:space:]]*=[[:space:]]*([0-9]+).*/\1/p' \
      "$EXPERIMENTS_DIR/$1.prm"
  fi
}
print_box \
  "Refinement cycles:  elliptic square $(cycles_of elliptic_interface_riesz_square), ball $(cycles_of elliptic_interface_riesz_ball); elasticity 2D $(cycles_of immersed_elasticity_riesz_mpi_2d), 3D $CYCLES_3D" \
  "To change them:     N_CYCLES=<n> ./compile_and_run_experiments.sh" \
  "                    (3D elasticity: at most $MAX_CYCLES_3D)" \
  "Results directory:  ${RESULTS_DIR#"$SCRIPT_DIR"/}/"
echo

mkdir -p "$RESULTS_DIR"
{
  echo "OP4FDD experiments, $(date '+%Y-%m-%d %H:%M'), immersed_elasticity_riesz_mpi on $N_RANKS rank(s)"
  echo "Parameters: $ORIGIN"
  # echo "The 3D elasticity experiments run $CYCLES_3D refinement cycles"
  if [[ -n "$N_CYCLES" ]]; then
    echo "N_CYCLES=$N_CYCLES overrides the refinement cycles: these are not the reference experiments"
  fi
  echo
} | tee "$SUMMARY"

for beta_2 in "${BETA_2_VALUES[@]}"; do
  run_experiment elliptic_interface_riesz square "beta_2_$beta_2" 2 1 \
    "Beta_2=$beta_2"
done

for beta_2 in "${BETA_2_VALUES[@]}"; do
  run_experiment elliptic_interface_riesz ball "beta_2_$beta_2" 2 1 \
    "Beta_2=$beta_2"
done

for pair in "${LAME_PAIRS[@]}"; do
  read -r lambda mu <<< "$pair"
  run_experiment immersed_elasticity_riesz_mpi 2d "lambda_${lambda}_mu_${mu}" \
    2 "$N_RANKS" "lambda immersed=$lambda" "mu immersed=$mu"
done

for pair in "${LAME_PAIRS[@]}"; do
  read -r lambda mu <<< "$pair"
  run_experiment immersed_elasticity_riesz_mpi 3d "lambda_${lambda}_mu_${mu}" \
    3 "$N_RANKS" "lambda immersed=$lambda" "mu immersed=$mu" \
    "Refinemented cycles=$CYCLES_3D"
done

echo
echo "Results are in $RESULTS_DIR, and the iteration tables in $SUMMARY"
if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "${#FAILED[@]} experiment(s) failed:" >&2
  printf '  %s\n' "${FAILED[@]}" >&2
  exit 1
fi
