#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.io import load_yaml, project_root, save_json


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/paper_qwen15b.yaml')
    args = p.parse_args()
    root = project_root()
    cfg = load_yaml(root / args.config)
    report = {'config': args.config, 'ok': True, 'issues': [], 'warnings': []}
    model = cfg.get('model', {})
    paper = cfg.get('paper_mode', {})
    if paper.get('require_real_model') and model.get('provider') != 'hf':
        report['ok'] = False
        report['issues'].append('paper_mode requires model.provider=hf')
    model_id = str(model.get('model_id', ''))
    if model_id and Path(model_id).exists():
        path = Path(model_id)
        weights = list(path.glob('*.safetensors')) + list(path.glob('pytorch_model*.bin')) + list(path.glob('*.gguf'))
        if not weights:
            report['ok'] = False
            report['issues'].append(f'local model path has no weight files: {path}')
        if not (path / 'config.json').exists():
            report['ok'] = False
            report['issues'].append(f'local model path missing config.json: {path}')
        if not ((path / 'tokenizer.json').exists() or (path / 'tokenizer.model').exists()):
            report['ok'] = False
            report['issues'].append(f'local model path missing tokenizer.json or tokenizer.model: {path}')
    elif model.get('local_files_only'):
        report['ok'] = False
        report['issues'].append(f'local_files_only=true but model_id path does not exist: {model_id}')

    # Dataset validation: catch missing BIPIA records before the pipeline reaches 01_prepare_data.
    bench = cfg.get('benchmark', {})
    dataset = bench.get('dataset', 'synthetic')
    if dataset in {'bipia_jsonl', 'mixed_bipia_synthetic'}:
        data_path = root / str(bench.get('bipia_jsonl_path', 'data/raw/bipia/records.jsonl'))
        if not data_path.exists():
            report['ok'] = False
            report['issues'].append(
                f'bipia_jsonl dataset selected but file is missing: {data_path}. '
                'Either run scripts/00_convert_bipia_native.py after downloading BIPIA, '
                'or use configs/debug_hf.yaml for a synthetic real-model debug run.'
            )
        elif data_path.stat().st_size == 0:
            report['ok'] = False
            report['issues'].append(f'bipia_jsonl file exists but is empty: {data_path}')
        else:
            try:
                from src.utils.io import load_jsonl
                rows = load_jsonl(data_path)
                families = sorted({str(r.get('task_family', 'qa')) for r in rows})
                report['bipia_records'] = len(rows)
                report['bipia_task_families'] = families
                if dataset == 'bipia_jsonl':
                    requested = set(bench.get('task_families', []) or [])
                else:
                    requested = set(bench.get('bipia_task_families', []) or [])
                if requested:
                    family_counts = {fam: sum(1 for r in rows if str(r.get('task_family', 'qa')) == fam) for fam in sorted(requested)}
                    matched = sum(family_counts.values())
                    missing_requested = [fam for fam, count in family_counts.items() if count == 0]
                else:
                    family_counts = {fam: sum(1 for r in rows if str(r.get('task_family', 'qa')) == fam) for fam in families}
                    matched = len(rows)
                    missing_requested = []
                report['bipia_matching_records'] = matched
                report['bipia_matching_family_counts'] = family_counts
                if matched == 0:
                    report['ok'] = False
                    report['issues'].append(
                        'BIPIA records exist, but zero rows match the configured task-family filter. '
                        f'requested={sorted(requested) if requested else "ALL"}; available={families}. '
                        'For converted BIPIA table/email data, use task_families: [table_qa, email_qa].'
                    )
                if missing_requested:
                    report['ok'] = False
                    report['issues'].append(
                        'Some requested BIPIA task families are missing from records.jsonl. '
                        f'missing={missing_requested}; counts={family_counts}; available={families}. '
                        'Download/convert the missing native BIPIA files before running the paper configuration.'
                    )
            except Exception as exc:
                report['ok'] = False
                report['issues'].append(f'Could not inspect BIPIA JSONL {data_path}: {exc}')
    elif dataset not in {'synthetic', 'pubmedqa'}:
        report['ok'] = False
        report['issues'].append(f'Unknown benchmark.dataset: {dataset}')

    try:
        import torch
        report['torch'] = torch.__version__
        report['torch_cuda_build'] = torch.version.cuda
        report['cuda_available'] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            report['gpu_name'] = torch.cuda.get_device_name(0)
        elif paper.get('require_real_model'):
            report['ok'] = False
            report['issues'].append('CUDA is not available for paper-mode run')
    except Exception as exc:
        report['ok'] = False
        report['issues'].append(f'torch import failed: {exc}')
    out = root / 'outputs' / 'metrics' / 'setup_validation.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, out)
    print(json.dumps(report, indent=2))
    if not report['ok']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
