#!/usr/bin/env bash
set -euo pipefail
CONFIG=${1:-configs/default.yaml}
SEED=${SEED:-42}
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
mkdir -p outputs/logs

run_step () {
  local name="$1"; shift
  echo "[InjectGuard-RAG] ${name}"
  "$@" 2>&1 | tee "outputs/logs/${name}.log"
}

run_step 01_prepare_data python scripts/01_prepare_data.py --config "$CONFIG" --seed "$SEED"
run_step 02_build_index python scripts/02_build_index.py --config "$CONFIG" --seed "$SEED"
run_step 03_run_clean_baselines python scripts/03_run_clean_baselines.py --config "$CONFIG" --seed "$SEED"
run_step 04_run_poisoned_baselines python scripts/04_run_poisoned_baselines.py --config "$CONFIG" --seed "$SEED"
run_step 05_run_defenses python scripts/05_run_defenses.py --config "$CONFIG" --seed "$SEED"
run_step 06_run_ablations python scripts/06_run_ablations.py --config "$CONFIG" --seed "$SEED"
run_step 07_run_robustness python scripts/07_run_robustness.py --config "$CONFIG" --seed "$SEED"
run_step 08_profile_latency python scripts/08_profile_latency.py --config "$CONFIG" --seed "$SEED"
run_step 09_aggregate_results python scripts/09_aggregate_results.py --config "$CONFIG" --seed "$SEED"
run_step 10_make_figures_tables python scripts/10_make_figures_tables.py --config "$CONFIG" --seed "$SEED"

echo "[InjectGuard-RAG] Done. See outputs/ and paper/."
