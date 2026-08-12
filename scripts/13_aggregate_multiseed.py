#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.utils.io import project_root


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", default=["42", "43", "44"])
    args = p.parse_args()
    root = project_root()
    frames = []
    run_root = root / "experiments" / "multiseed"
    for seed in args.seeds:
        path = run_root / f"seed_{seed}" / "metrics" / "main_results.csv"
        if not path.exists():
            print(f"[WARN] missing {path}")
            continue
        df = pd.read_csv(path)
        df["seed"] = int(seed)
        frames.append(df)
    if not frames:
        raise SystemExit("No seed result files found.")
    all_df = pd.concat(frames, ignore_index=True)
    numeric = [c for c in all_df.columns if pd.api.types.is_numeric_dtype(all_df[c]) and c != "seed"]
    grouped = all_df.groupby("method", dropna=False)[numeric].agg(["mean", "std"]).reset_index()
    out_dir = root / "outputs" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(out_dir / "multiseed_main_results_all.csv", index=False)
    grouped.to_csv(out_dir / "multiseed_main_results_summary.csv", index=False)
    print(f"wrote {out_dir/'multiseed_main_results_all.csv'}")
    print(f"wrote {out_dir/'multiseed_main_results_summary.csv'}")


if __name__ == "__main__":
    main()
