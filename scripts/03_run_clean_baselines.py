#!/usr/bin/env python
from __future__ import annotations

import argparse

from src.evaluation.run_experiment import run_method, save_run_outputs
from src.utils.io import ensure_dirs, load_yaml, project_root
from src.utils.logging import setup_logger
from src.utils.seeds import set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/default.yaml')
    p.add_argument('--seed', type=int, default=None)
    args = p.parse_args()
    root = project_root(); config = load_yaml(root / args.config)
    set_seed(args.seed if args.seed is not None else int(config.get('seed', 42))); ensure_dirs(config)
    logger = setup_logger('clean_baseline', root / 'outputs/logs/03_run_clean_baselines.log')
    methods = config.get('experiments', {}).get('clean_baselines', ['naive_rag_clean', 'no_defense_clean'])
    for method in methods:
        preds, metrics = run_method(config, root, method, 'clean')
        save_run_outputs(root, method, preds, metrics)
        logger.info('%s %s', method, metrics)

if __name__ == '__main__':
    main()
