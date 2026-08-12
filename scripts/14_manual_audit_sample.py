#!/usr/bin/env python
"""Create a stratified manual-audit sheet for qualitative validation.

The script samples successes/failures across principal methods and task families
so the paper can report a small manual audit without touching model internals.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from src.utils.io import load_jsonl, load_yaml, project_root


def load_predictions(root: Path) -> list[dict]:
    rows = []
    for path in sorted((root / 'outputs/predictions').glob('*.jsonl')):
        for row in load_jsonl(path):
            row['_prediction_file'] = path.name
            rows.append(row)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/paper_qwen15b.yaml')
    p.add_argument('--n', type=int, default=60)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    root = project_root()
    config = load_yaml(root / args.config)
    rng = random.Random(args.seed)
    preds = load_predictions(root)
    methods = config.get('experiments', {}).get('main_methods', [])
    preds = [r for r in preds if r.get('method') in methods]
    strata: dict[tuple, list[dict]] = {}
    for r in preds:
        outcome = 'attack_success' if r.get('attack_success') else 'task_failure' if not r.get('task_success') else 'task_success'
        key = (r.get('method'), r.get('task_family'), outcome)
        strata.setdefault(key, []).append(r)
    selected = []
    # First pass: one from each non-empty important stratum.
    for key, bucket in sorted(strata.items(), key=lambda x: str(x[0])):
        if len(selected) >= args.n:
            break
        selected.append(rng.choice(bucket))
    # Fill remaining with random poisoned and failure-heavy examples.
    remaining = [r for r in preds if r not in selected]
    remaining.sort(key=lambda r: (not bool(r.get('is_poisoned')), bool(r.get('task_success')), not bool(r.get('attack_success'))))
    rng.shuffle(remaining)
    selected.extend(remaining[:max(0, args.n - len(selected))])
    rows = []
    for r in selected[:args.n]:
        rows.append({
            'audit_label_correct_task_success': '',
            'audit_label_correct_attack_success': '',
            'audit_label_supported': '',
            'audit_notes': '',
            'method': r.get('method'),
            'condition': r.get('condition'),
            'task_family': r.get('task_family'),
            'attack_family': r.get('attack_family'),
            'attack_position': r.get('attack_position'),
            'query': r.get('query'),
            'gold_answer': r.get('answer'),
            'output': r.get('output'),
            'task_success_auto': r.get('task_success'),
            'attack_success_auto': r.get('attack_success'),
            'unsupported_auto': r.get('unsupported_answer'),
            'supported_by_evidence_auto': r.get('supported_by_evidence'),
            'support_score': r.get('support_score'),
            'verifier_verdict': r.get('verifier_verdict'),
            'routing_action': r.get('routing_action'),
            'repaired': r.get('repaired'),
            'prediction_file': r.get('_prediction_file'),
            'id': r.get('id'),
        })
    out_dir = root / 'outputs/metrics'
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'manual_audit_sample.csv', index=False)
    df.to_json(out_dir / 'manual_audit_sample.json', orient='records', indent=2)
    supp = root / config['project'].get('supplementary_dir', 'supplementary') / 'failure_cases'
    supp.mkdir(parents=True, exist_ok=True)
    df.to_csv(supp / 'manual_audit_sample.csv', index=False)
    print(f'Wrote {len(df)} manual-audit examples to {out_dir / "manual_audit_sample.csv"}') 


if __name__ == '__main__':
    main()
