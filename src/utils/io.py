"""I/O helpers for InjectGuard-RAG."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import yaml


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open('r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def save_yaml(obj: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def ensure_dirs(config: dict[str, Any]) -> None:
    root = project_root()
    output_dir = root / config['project'].get('output_dir', 'outputs')
    paper_dir = root / config['project'].get('paper_dir', 'paper')
    supplementary_dir = root / config['project'].get('supplementary_dir', 'supplementary')
    for p in [
        output_dir / 'metrics', output_dir / 'predictions', output_dir / 'figures',
        output_dir / 'tables' / 'latex_tables', output_dir / 'logs',
        paper_dir / 'tables', paper_dir / 'figures',
        supplementary_dir / 'prompts', supplementary_dir / 'attack_templates',
        supplementary_dir / 'extended_results', supplementary_dir / 'failure_cases',
        root / 'data' / 'raw', root / 'data' / 'processed', root / 'data' / 'attacks',
        root / 'experiments'
    ]:
        p.mkdir(parents=True, exist_ok=True)


def save_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def load_json(path: str | Path) -> Any:
    with Path(path).open('r', encoding='utf-8') as f:
        return json.load(f)


def save_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    import pandas as pd
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def read_csv(path: str | Path):
    import pandas as pd
    return pd.read_csv(path)


def append_jsonl(row: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
