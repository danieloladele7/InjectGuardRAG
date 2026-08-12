"""Result aggregation and LaTeX export."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def write_latex_table(df: pd.DataFrame, path: str | Path, caption: str, label: str, float_format: str = '%.3f') -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tex = df.to_latex(index=False, escape=True, caption=caption, label=label, float_format=float_format)
    path.write_text(tex, encoding='utf-8')


def select_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df[[c for c in cols if c in df.columns]].copy()
