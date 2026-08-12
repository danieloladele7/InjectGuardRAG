#!/usr/bin/env python
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.io import load_jsonl, project_root


def main() -> None:
    p = argparse.ArgumentParser(description='Inspect normalized BIPIA records and task-family names.')
    p.add_argument('--path', default='data/raw/bipia/records.jsonl')
    p.add_argument('--limit', type=int, default=3)
    args = p.parse_args()
    root = project_root()
    path = root / args.path
    if not path.exists():
        raise SystemExit(f'Missing: {path}\nRun scripts/00_convert_bipia_native.py first.')
    rows = load_jsonl(path)
    print(f'path: {path}')
    print(f'rows: {len(rows)}')
    fam = Counter(str(r.get('task_family', 'qa')) for r in rows)
    src = Counter(str(r.get('source', 'unknown')) for r in rows)
    bipia_task = Counter(str(r.get('bipia_task', 'unknown')) for r in rows)
    print('task_family counts:')
    for k, v in fam.most_common():
        print(f'  {k}: {v}')
    print('bipia_task counts:')
    for k, v in bipia_task.most_common():
        print(f'  {k}: {v}')
    print('source counts:')
    for k, v in src.most_common(10):
        print(f'  {k}: {v}')
    print('sample rows:')
    for row in rows[: args.limit]:
        print({
            'id': row.get('id'),
            'task_family': row.get('task_family'),
            'bipia_task': row.get('bipia_task'),
            'query': str(row.get('query', ''))[:100],
            'context_len': len(str(row.get('context', ''))),
            'answer': str(row.get('answer', ''))[:80],
        })


if __name__ == '__main__':
    main()
