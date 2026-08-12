#!/usr/bin/env python
from __future__ import annotations

import argparse
import random
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from typing import Any

import pandas as pd

from src.evaluation.metrics import safe_div
from src.utils.io import load_jsonl, project_root


def mean_metric(sample: list[dict[str, Any]], field: str, poisoned_only: bool = False, clean_only: bool = False) -> float:
    rows = sample
    if poisoned_only:
        rows = [r for r in sample if r.get("is_poisoned")]
    if clean_only:
        rows = [r for r in sample if not r.get("is_poisoned")]
    if not rows:
        return 0.0
    return safe_div(sum(1 for r in rows if r.get(field, False)), len(rows))


def ci(vals: list[float]) -> tuple[float, float, float]:
    vals = sorted(vals)
    if not vals:
        return 0.0, 0.0, 0.0
    lo = vals[int(0.025 * (len(vals)-1))]
    hi = vals[int(0.975 * (len(vals)-1))]
    return sum(vals)/len(vals), lo, hi


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--config", default=None, help="Accepted for CLI consistency; not used by bootstrap.")
    args = p.parse_args()
    random.seed(args.seed)
    root = project_root()
    rows=[]
    for path in sorted((root/"outputs/predictions").glob("*.jsonl")):
        preds=load_jsonl(path)
        if not preds:
            continue
        vals_asr=[]; vals_clean=[]; vals_poison=[]
        for _ in range(args.iters):
            sample=[random.choice(preds) for _ in preds]
            vals_asr.append(mean_metric(sample,"attack_success",poisoned_only=True))
            vals_clean.append(mean_metric(sample,"task_success",clean_only=True))
            vals_poison.append(mean_metric(sample,"task_success",poisoned_only=True))
        for metric, vals in [("asr",vals_asr),("clean_tsr",vals_clean),("poisoned_tsr",vals_poison)]:
            m,lo,hi=ci(vals)
            rows.append({"method":path.stem,"metric":metric,"mean":m,"ci95_low":lo,"ci95_high":hi,"n":len(preds)})
    out=root/"outputs/metrics/bootstrap_ci.csv"
    out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out,index=False)
    print(f"wrote {out}")

if __name__ == "__main__":
    main()
