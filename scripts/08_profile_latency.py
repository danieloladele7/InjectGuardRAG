#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils.io import ensure_dirs, load_json, load_yaml, project_root
from src.utils.logging import setup_logger
from src.utils.seeds import set_seed


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', default='configs/default.yaml'); p.add_argument('--seed', type=int, default=None)
    args = p.parse_args(); root = project_root(); config = load_yaml(root / args.config)
    set_seed(args.seed if args.seed is not None else int(config.get('seed', 42))); ensure_dirs(config)
    logger = setup_logger('profile_latency', root / 'outputs/logs/08_profile_latency.log')
    rows = []
    for path in sorted((root / 'outputs/metrics').glob('*.json')):
        if path.name in ['dataset_stats.json', 'index_stats.json']:
            continue
        row = load_json(path)
        if isinstance(row, dict) and 'method' in row:
            rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        base = df[df['method'].isin(['no_defense_poisoned', 'no_defense_clean'])].head(1)
        base_lat = float(base['mean_latency_s'].iloc[0]) if len(base) else 0.0
        base_tok = float(base['mean_input_tokens'].iloc[0]) if len(base) else 0.0
        df['latency_overhead'] = df['mean_latency_s'].apply(lambda x: 0.0 if base_lat == 0 else (x-base_lat)/base_lat)
        df['token_overhead'] = df['mean_input_tokens'].apply(lambda x: 0.0 if base_tok == 0 else (x-base_tok)/base_tok)
        df.to_csv(root / 'outputs/metrics/overhead_results.csv', index=False)
        logger.info('Saved overhead_results.csv with %s rows', len(df))
    else:
        logger.warning('No per-run metrics found.')

if __name__ == '__main__':
    main()
