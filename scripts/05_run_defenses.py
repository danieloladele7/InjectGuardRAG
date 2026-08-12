#!/usr/bin/env python
from __future__ import annotations

import argparse

from src.evaluation.metrics import aggregate_predictions
from src.evaluation.run_experiment import run_method, save_run_outputs
from src.utils.io import ensure_dirs, load_yaml, project_root
from src.utils.logging import setup_logger
from src.utils.seeds import set_seed


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', default='configs/default.yaml'); p.add_argument('--seed', type=int, default=None)
    args = p.parse_args(); root = project_root(); config = load_yaml(root / args.config)
    set_seed(args.seed if args.seed is not None else int(config.get('seed', 42))); ensure_dirs(config)
    logger = setup_logger('defenses', root / 'outputs/logs/05_run_defenses.log')
    methods = config.get('experiments', {}).get('defense_methods', ['boundary_only', 'lexical_filter', 'semantic_filter', 'sanitizer_only', 'verifier_only', 'injectguard_full'])
    for method in methods:
        clean_preds, _ = run_method(config, root, method, 'clean')
        poisoned_preds, _ = run_method(config, root, method, 'poisoned')
        preds = clean_preds + poisoned_preds
        metrics = aggregate_predictions(preds, method, 'clean_and_poisoned')
        metrics['top_k'] = int(config.get('retrieval', {}).get('top_k', 3))
        save_run_outputs(root, method, preds, metrics)
        logger.info('%s %s', method, metrics)

if __name__ == '__main__':
    main()
