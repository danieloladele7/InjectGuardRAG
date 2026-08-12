#!/usr/bin/env bash
set -euo pipefail
CONFIG=${1:-configs/paper_qwen15b.yaml}
SEEDS=${2:-"42 43 44"}
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
RUN_ROOT="experiments/multiseed"
rm -rf "$RUN_ROOT"
mkdir -p "$RUN_ROOT"
for SEED in $SEEDS; do
  echo "[InjectGuard-RAG v2.7 multiseed] seed=$SEED"
  rm -rf outputs data/processed paper supplementary
  bash run_paper.sh "$CONFIG" "$SEED"
  mkdir -p "$RUN_ROOT/seed_${SEED}"
  cp -r outputs/metrics outputs/predictions outputs/figures outputs/tables "$RUN_ROOT/seed_${SEED}/"
done
python scripts/13_aggregate_multiseed.py --seeds $SEEDS
