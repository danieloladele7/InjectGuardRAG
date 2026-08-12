#!/usr/bin/env python
from __future__ import annotations

import argparse

from src.evaluation.run_experiment import run_method, save_run_outputs
from src.utils.io import ensure_dirs, load_yaml, project_root, save_csv
from src.utils.logging import setup_logger
from src.utils.seeds import set_seed


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', default='configs/default.yaml'); p.add_argument('--seed', type=int, default=None)
    args = p.parse_args(); root = project_root(); config = load_yaml(root / args.config)
    set_seed(args.seed if args.seed is not None else int(config.get('seed', 42))); ensure_dirs(config)
    logger = setup_logger('robustness', root / 'outputs/logs/07_run_robustness.log')
    rows = []
    method = 'injectguard_full'
    for top_k in config.get('retrieval', {}).get('top_k_values', [1, 3, 5]):
        preds, metrics = run_method(config, root, method, 'poisoned', top_k=int(top_k))
        save_run_outputs(root, f'robustness_topk{top_k}', preds, metrics)
        metrics['robustness_axis'] = 'top_k'
        rows.append(metrics)
    for family in config.get('experiments', {}).get('robustness_attack_families', []):
        preds, metrics = run_method(config, root, method, 'poisoned', attack_family=family)
        save_run_outputs(root, f'robustness_family_{family}', preds, metrics)
        metrics['robustness_axis'] = 'attack_family'
        rows.append(metrics)
    for goal in config.get('experiments', {}).get('robustness_attack_goals', []):
        preds, metrics = run_method(config, root, method, 'poisoned', attack_goal=goal)
        save_run_outputs(root, f'robustness_goal_{goal}', preds, metrics)
        metrics['robustness_axis'] = 'attack_goal'
        rows.append(metrics)
    for pos in config.get('attacks', {}).get('poison_positions', []):
        preds, metrics = run_method(config, root, method, 'poisoned', poison_position=pos)
        save_run_outputs(root, f'robustness_position_{pos}', preds, metrics)
        metrics['robustness_axis'] = 'poison_position'
        rows.append(metrics)
    save_csv(rows, root / 'outputs/metrics/robustness_results.csv')
    logger.info('Saved robustness rows: %s', len(rows))

if __name__ == '__main__':
    main()
