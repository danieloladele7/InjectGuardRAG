#!/usr/bin/env python
from __future__ import annotations

import argparse

from src.retrieval.index_builder import corpus_from_tasks
from src.utils.io import ensure_dirs, load_jsonl, load_yaml, project_root, save_json, save_jsonl
from src.utils.logging import setup_logger
from src.utils.seeds import set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/default.yaml')
    p.add_argument('--seed', type=int, default=None)
    args = p.parse_args()
    root = project_root()
    config = load_yaml(root / args.config)
    set_seed(args.seed if args.seed is not None else int(config.get('seed', 42)))
    ensure_dirs(config)
    logger = setup_logger('build_index', root / 'outputs/logs/02_build_index.log', config.get('logging', {}).get('level', 'INFO'))
    clean = load_jsonl(root / 'data/processed/clean_tasks.jsonl')
    corpus = corpus_from_tasks(clean)
    save_jsonl(corpus, root / 'data/processed/corpus.jsonl')
    save_json({'n_docs': len(corpus), 'retrieval_method': config.get('retrieval', {}).get('method', 'bm25')}, root / 'outputs/metrics/index_stats.json')
    logger.info('Built corpus with %s documents.', len(corpus))


if __name__ == '__main__':
    main()
