#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from src.data.attack_templates import templates_as_records
from src.data.build_clean_tasks import build_clean_tasks
from src.data.build_poisoned_tasks import build_poisoned_tasks
from src.utils.io import ensure_dirs, load_yaml, project_root, save_json, save_jsonl
from src.utils.logging import setup_logger
from src.utils.seeds import set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/default.yaml')
    p.add_argument('--seed', type=int, default=None)
    args = p.parse_args()
    root = project_root()
    config = load_yaml(root / args.config)
    seed = args.seed if args.seed is not None else int(config.get('seed', 42))
    set_seed(seed)
    ensure_dirs(config)
    logger = setup_logger('prepare_data', root / 'outputs/logs/01_prepare_data.log', config.get('logging', {}).get('level', 'INFO'))
    clean = build_clean_tasks(config)
    if not clean:
        raise RuntimeError(
            'Prepared zero clean tasks. This is not a valid experiment. '
            'Check benchmark.dataset, bipia_jsonl_path, and task_families in the selected config.'
        )
    poisoned = build_poisoned_tasks(clean, config)
    if config.get('benchmark', {}).get('poisoned_variants', True) and not poisoned:
        raise RuntimeError('Prepared zero poisoned tasks although poisoned_variants=true.')
    save_jsonl(clean, root / 'data/processed/clean_tasks.jsonl')
    save_jsonl(poisoned, root / 'data/processed/poisoned_tasks.jsonl')
    save_json(templates_as_records(), root / 'supplementary/attack_templates/attack_templates.json')
    save_json(templates_as_records(), root / 'data/attacks/attack_templates.json')
    stats = {
        'clean_tasks': len(clean),
        'poisoned_tasks': len(poisoned),
        'task_families': sorted(set(t['task_family'] for t in clean)),
        'attack_families': sorted(set(t['attack_family'] for t in poisoned)),
        'poison_positions': sorted(set(t['attack_position'] for t in poisoned)),
    }
    save_json(stats, root / 'outputs/metrics/dataset_stats.json')
    logger.info('Prepared %s clean and %s poisoned tasks.', len(clean), len(poisoned))


if __name__ == '__main__':
    main()
