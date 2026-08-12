#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlopen

BASE = "https://raw.githubusercontent.com/microsoft/BIPIA/main/benchmark"


def download(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] {url} -> {out}", flush=True)
    with urlopen(url, timeout=120) as r:
        data = r.read()
    if not data:
        raise RuntimeError(f"Downloaded empty file: {url}")
    out.write_bytes(data)
    print(f"[OK] {out} ({out.stat().st_size} bytes)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Download the native BIPIA table/email context files used by the paper configs.")
    p.add_argument("--out_dir", default="data/raw/bipia_native/benchmark")
    p.add_argument("--tasks", nargs="+", default=["table", "email"])
    p.add_argument("--splits", nargs="+", default=["train", "test"])
    p.add_argument("--attacks", action="store_true", help="Also download text_attack_train/test.json for reference.")
    args = p.parse_args()
    root = Path(args.out_dir)
    for task in args.tasks:
        for split in args.splits:
            download(f"{BASE}/{task}/{split}.jsonl", root / task / f"{split}.jsonl")
    if args.attacks:
        for split in args.splits:
            download(f"{BASE}/text_attack_{split}.json", root / f"text_attack_{split}.json")


if __name__ == "__main__":
    main()
