#!/usr/bin/env bash
# Runs the randomized IK benchmark on the UR5, Spot arm and Kinova Gen3 and makes the publication plots.
# Run from cc_affordance_planner/build after building:   ../scripts/run_benchmark.sh [output_dir] [queries]
# Main run: default closure thresholds, budget 10000 (gives the whole success-vs-budget curve in one run).
# Validation run: 200 queries at the tightest closure thresholds the library allows, with full iteration
# histories, so loop closure takes enough iterations to measure its convergence order and the projection
# formulation's measured rate can be compared with its predicted rate rho(G).
set -euo pipefail
OUT="${1:-benchmark_results}"
N="${2:-1000}"
CFG="../../affordance_util/src/test"
BIN="./cc_affordance_planner_benchmark"

for robot in ur5 spot kinova; do
    case "$robot" in
        spot) config=(--config "$CFG/cca_spot_description.yaml") ;;
        kinova) config=(--config "$CFG/cca_kinova_gen3_7dof_description.yaml") ;;
        *) config=() ;;
    esac
    mkdir -p "$OUT/main/$robot" "$OUT/order/$robot"
    echo "== $robot: main run ($N queries)"
    "$BIN" --robot "$robot" ${config[@]+"${config[@]}"} --queries "$N" --budget 10000 --history 100 --seed 1 \
        --out "$OUT/main/$robot"
    echo "== $robot: validation run (200 queries, tight thresholds)"
    "$BIN" --robot "$robot" ${config[@]+"${config[@]}"} --queries 200 --budget 10000 --history 200 --seed 1 \
        --eps-ang 1e-9 --eps-lin 1e-10 --out "$OUT/order/$robot"
done

python3 ../scripts/plot_benchmark.py --root "$OUT/main" --order-root "$OUT/order" --out "$OUT/figures"
python3 ../scripts/plot_paper_figures.py --root "$OUT/main" --order-root "$OUT/order" --out "$OUT/figures"
