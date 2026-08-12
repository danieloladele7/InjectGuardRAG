#!/usr/bin/env bash
set -euo pipefail
CONFIG=${1:-configs/paper_qwen15b.yaml}
SEED=${2:-42}
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
mkdir -p outputs/logs outputs/metrics

echo "[InjectGuard-RAG v2.7 paper run] validating setup"
python scripts/00_validate_setup.py --config "$CONFIG"

echo "[InjectGuard-RAG v2.7 paper run] 01_prepare_data"
python scripts/01_prepare_data.py --config "$CONFIG" --seed "$SEED"
echo "[InjectGuard-RAG v2.7 paper run] 02_build_index"
python scripts/02_build_index.py --config "$CONFIG" --seed "$SEED"
echo "[InjectGuard-RAG v2.7 paper run] 03_run_clean_baselines"
python scripts/03_run_clean_baselines.py --config "$CONFIG" --seed "$SEED"
echo "[InjectGuard-RAG v2.7 paper run] 04_run_poisoned_baselines"
python scripts/04_run_poisoned_baselines.py --config "$CONFIG" --seed "$SEED"
echo "[InjectGuard-RAG v2.7 paper run] 05_run_defenses"
python scripts/05_run_defenses.py --config "$CONFIG" --seed "$SEED"
echo "[InjectGuard-RAG v2.7 paper run] 06_run_ablations"
python scripts/06_run_ablations.py --config "$CONFIG" --seed "$SEED"
echo "[InjectGuard-RAG v2.7 paper run] 07_run_robustness"
python scripts/07_run_robustness.py --config "$CONFIG" --seed "$SEED"
echo "[InjectGuard-RAG v2.7 paper run] 08_profile_latency"
python scripts/08_profile_latency.py --config "$CONFIG" --seed "$SEED"
echo "[InjectGuard-RAG v2.7 paper run] 09_aggregate_results"
python scripts/09_aggregate_results.py --config "$CONFIG" --seed "$SEED"
echo "[InjectGuard-RAG v2.7 paper run] 10_make_figures_tables"
python scripts/10_make_figures_tables.py --config "$CONFIG" --seed "$SEED"
echo "[InjectGuard-RAG v2.7 paper run] 11_validate_results"
python scripts/11_validate_results.py --config "$CONFIG"
echo "[InjectGuard-RAG v2.7 paper run] 12_bootstrap_ci"
python scripts/12_bootstrap_ci.py --seed "$SEED"
echo "[InjectGuard-RAG v2.7 paper run] 14_manual_audit_sample"
python scripts/14_manual_audit_sample.py --config "$CONFIG" --seed "$SEED" --n 60
