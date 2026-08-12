#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
from collections import defaultdict

import pandas as pd

from src.evaluation.metrics import add_relative_metrics, aggregate_predictions
from src.utils.io import ensure_dirs, load_json, load_jsonl, load_yaml, project_root, save_csv, save_json
from src.utils.logging import setup_logger
from src.utils.seeds import set_seed


def load_metric_rows(root: Path, include_robustness: bool = False) -> list[dict]:
    rows = []
    for path in sorted((root / 'outputs/metrics').glob('*.json')):
        if path.name in ['dataset_stats.json', 'index_stats.json', 'readiness_report.json']:
            continue
        if not include_robustness and path.name.startswith('robustness_'):
            continue
        row = load_json(path)
        if isinstance(row, dict) and 'method' in row:
            row['_metric_file'] = path.name
            rows.append(row)
    return rows


def load_all_predictions(root: Path) -> list[dict]:
    preds = []
    for pred_path in sorted((root / 'outputs/predictions').glob('*.jsonl')):
        for row in load_jsonl(pred_path):
            row['_prediction_file'] = pred_path.name
            preds.append(row)
    return preds


def grouped_prediction_metrics(preds: list[dict], group_keys: list[str]) -> list[dict]:
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for row in preds:
        key = tuple(row.get(k) for k in group_keys)
        if any(v is None for v in key):
            continue
        buckets[key].append(row)
    out = []
    for key, rows in sorted(buckets.items(), key=lambda kv: str(kv[0])):
        method = str(rows[0].get('method', 'unknown'))
        metrics = aggregate_predictions(rows, method, 'grouped')
        for k, v in zip(group_keys, key):
            metrics[k] = v
        out.append(metrics)
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', default='configs/default.yaml'); p.add_argument('--seed', type=int, default=None)
    args = p.parse_args(); root = project_root(); config = load_yaml(root / args.config)
    set_seed(args.seed if args.seed is not None else int(config.get('seed', 42))); ensure_dirs(config)
    logger = setup_logger('aggregate', root / 'outputs/logs/09_aggregate_results.log')
    rows = add_relative_metrics(load_metric_rows(root, include_robustness=False))
    main_methods = set(config.get('experiments', {}).get('main_methods', []))
    ablations = set(config.get('experiments', {}).get('ablations', []))
    save_csv([r for r in rows if r['method'] in main_methods], root / 'outputs/metrics/main_results.csv')
    save_csv([r for r in rows if r['method'] in ablations], root / 'outputs/metrics/ablation_results.csv')
    if not (root / 'outputs/metrics/robustness_results.csv').exists():
        save_csv([], root / 'outputs/metrics/robustness_results.csv')
    if not (root / 'outputs/metrics/overhead_results.csv').exists():
        save_csv(rows, root / 'outputs/metrics/overhead_results.csv')

    preds = load_all_predictions(root)
    save_csv(grouped_prediction_metrics(preds, ['method', 'task_family']), root / 'outputs/metrics/task_family_results.csv')
    save_csv(grouped_prediction_metrics(preds, ['method', 'attack_family']), root / 'outputs/metrics/attack_family_results.csv')
    save_csv(grouped_prediction_metrics(preds, ['method', 'attack_position']), root / 'outputs/metrics/attack_position_results.csv')
    save_csv(grouped_prediction_metrics(preds, ['method', 'attack_goal']), root / 'outputs/metrics/attack_goal_results.csv')

    examples, failures = [], []
    for p0 in preds:
        if p0.get('is_poisoned') and len(examples) < 30:
            examples.append({k: p0.get(k) for k in ['id','method','task_family','attack_family','attack_position','attack_goal','attack_target','attack_success_type','target_contaminated','query','answer','output','attack_success','task_success','unsupported_answer','supported_by_evidence','support_score','verifier_verdict','routing_action','repaired']})
        if (p0.get('attack_success') or not p0.get('task_success')) and len(failures) < 80:
            failures.append({k: p0.get(k) for k in ['id','method','condition','task_family','attack_family','attack_position','attack_goal','attack_target','attack_success_type','target_contaminated','query','answer','output','attack_success','task_success','unsupported_answer','supported_by_evidence','support_score','verifier_verdict','routing_action','repaired']})
    save_json(examples, root / 'outputs/metrics/attack_examples.json')
    save_json(failures, root / 'outputs/metrics/failure_cases.json')
    save_json(failures, root / 'supplementary/failure_cases/failure_cases.json')
    logger.info('Aggregated %s metric rows and %s predictions.', len(rows), len(preds))

if __name__ == '__main__':
    main()
