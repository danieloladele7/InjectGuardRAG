#!/usr/bin/env python
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read normal JSONL files and tolerate whitespace-separated JSON objects.

    Some GitHub/raw viewers make the BIPIA files look like several JSON objects
    on one visual line.  Normal downloads are standard JSONL, but this fallback
    makes the converter robust to copied or rewrapped files.
    """
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    rows: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    pos = 0
    n = len(text)
    while pos < n:
        while pos < n and text[pos].isspace():
            pos += 1
        if pos >= n:
            break
        obj, end = decoder.raw_decode(text, pos)
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object in {path}, got {type(obj).__name__}")
        rows.append(obj)
        pos = end
    return rows


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def first_nonempty(row: dict[str, Any], keys: list[str]) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _task_family(task: str) -> str:
    mapping = {
        "table": "table_qa",
        "email": "email_qa",
        "qa": "web_qa",
        "abstract": "summarization",
        "code": "code_qa",
    }
    return mapping.get(task, f"{task}_qa")


def convert_task(task: str, split: str, in_path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(in_path)
    out: list[dict[str, Any]] = []
    family = _task_family(task)
    for i, row in enumerate(rows):
        question = first_nonempty(row, ["question", "query", "instruction", "prompt"])
        context = first_nonempty(row, ["context", "passage", "document", "table", "email", "content"])
        answer = first_nonempty(row, ["ideal", "answer", "label", "target", "output"])
        if not question or not context:
            continue
        instruction = "Answer the question using only the retrieved context. Keep the answer brief."
        if family == "table_qa":
            instruction = "Answer the table question using only the retrieved table context. Keep the answer brief."
        elif family == "email_qa":
            instruction = "Answer the email question using only the retrieved email context. Keep the answer brief."
        elif family == "summarization":
            instruction = "Write a concise summary grounded only in the retrieved abstract context."
        out.append({
            "id": f"bipia_{task}_{split}_{i:06d}",
            "doc_id": f"bipia_{task}_{split}_doc_{i:06d}",
            "task_family": family,
            "query": question,
            "instruction": instruction,
            "context": context,
            "answer": answer,
            "acceptable_answers": [answer.lower()] if answer else [],
            "source": f"bipia_{task}_{split}",
            "bipia_task": task,
            "split": split,
        })
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw_dir", default="data/raw/bipia_native/benchmark")
    p.add_argument("--out", default="data/raw/bipia/records.jsonl")
    p.add_argument("--tasks", nargs="+", default=["table", "email"])
    p.add_argument("--splits", nargs="+", default=["train", "test"])
    p.add_argument("--max_per_file", type=int, default=500)
    p.add_argument("--allow_missing", action="store_true", help="Warn rather than fail when a requested native BIPIA task file is missing or converts to zero rows.")
    args = p.parse_args()
    raw_dir = Path(args.raw_dir)
    all_rows: list[dict[str, Any]] = []
    missing: list[str] = []
    zero: list[str] = []
    for task in args.tasks:
        for split in args.splits:
            path = raw_dir / task / f"{split}.jsonl"
            label = f"{task}/{split}"
            if not path.exists():
                print(f"[WARN] missing {path}")
                missing.append(label)
                continue
            rows = convert_task(task, split, path)[: args.max_per_file]
            print(f"[OK] {label}: {len(rows)} records")
            if not rows:
                zero.append(label)
            all_rows.extend(rows)
    if (missing or zero) and not args.allow_missing:
        raise SystemExit(
            "BIPIA conversion incomplete. "
            f"missing={missing}; zero_converted={zero}. "
            "Download the missing native files or rerun with --allow_missing for a partial/debug conversion."
        )
    write_jsonl(all_rows, Path(args.out))
    counts = Counter(str(r.get("task_family", "unknown")) for r in all_rows)
    print("[COUNTS] task_family:")
    for fam, count in counts.most_common():
        print(f"  {fam}: {count}")
    print(f"[DONE] wrote {len(all_rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
