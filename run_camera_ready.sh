
#!/usr/bin/env bash
set -euo pipefail
CONFIG="${1:-configs/camera_ready_qwen.yaml}"
SEED="${2:-42}"
echo "[camera-ready] running config=$CONFIG seed=$SEED"
python scripts/00_validate_setup.py --config "$CONFIG"
python scripts/15_export_cue_list.py
python scripts/01_prepare_data.py --config "$CONFIG" --seed "$SEED"
python scripts/02_build_index.py --config "$CONFIG"
python scripts/03_run_clean_baselines.py --config "$CONFIG" --seed "$SEED"
python scripts/04_run_poisoned_baselines.py --config "$CONFIG" --seed "$SEED"
python scripts/05_run_defenses.py --config "$CONFIG" --seed "$SEED"
python scripts/06_run_ablations.py --config "$CONFIG" --seed "$SEED"
python scripts/07_run_robustness.py --config "$CONFIG" --seed "$SEED"
python scripts/08_profile_latency.py --config "$CONFIG" --seed "$SEED"
python scripts/09_aggregate_results.py --config "$CONFIG"
python scripts/12_bootstrap_ci.py --config "$CONFIG"
python scripts/10_make_figures_tables.py --config "$CONFIG"
python scripts/14_manual_audit_sample.py --config "$CONFIG"
python scripts/11_validate_results.py --config "$CONFIG"
