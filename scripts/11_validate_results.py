#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from typing import Any

import pandas as pd

from src.utils.io import load_jsonl, load_yaml, project_root, save_json


def _read_predictions(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((root / "outputs" / "predictions").glob("*.jsonl")):
        try:
            for row in load_jsonl(path):
                row["_file"] = path.name
                rows.append(row)
        except FileNotFoundError:
            continue
    return rows


def _main_metrics(root: Path) -> pd.DataFrame:
    path = root / "outputs" / "metrics" / "main_results.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def validate(root: Path, config: dict[str, Any], min_latency: float, min_vram: float) -> dict[str, Any]:
    preds = _read_predictions(root)
    main = _main_metrics(root)
    paper = config.get("paper_mode", {})
    issues: list[str] = []
    warnings: list[str] = []
    if not preds:
        issues.append("No prediction JSONL files found.")
    providers = sorted({str(p.get("model_provider", "missing")) for p in preds})
    real_flags = sorted({str(p.get("is_real_model", "missing")) for p in preds})
    if not providers or providers == ["missing"]:
        issues.append("Predictions do not include model_provider metadata; rerun with v2.2 code.")
    if "heuristic" in providers:
        if bool(paper.get("require_real_model", False)):
            issues.append("Heuristic provider detected. These results are smoke-test outputs, not manuscript evidence.")
        else:
            warnings.append("Heuristic provider detected; valid only for smoke testing, not manuscript evidence.")
    if "False" in real_flags or "missing" in real_flags:
        issues.append("Some predictions are not marked as real model generations.")
    min_records = int(paper.get("min_prediction_records", 0))
    if min_records and len(preds) < min_records:
        issues.append(f"Only {len(preds)} prediction records found; paper mode requires at least {min_records}.")
    required_families = set(paper.get("require_task_families", []) or [])
    observed_families = sorted({str(p.get("task_family")) for p in preds if p.get("task_family")})
    missing_families = sorted(required_families.difference(observed_families))
    if missing_families:
        issues.append(f"Missing required task families: {missing_families}; observed={observed_families}")
    uses_chat = sorted({str(p.get("model_uses_chat_template", "missing")) for p in _metric_like_rows(root)})
    if "False" in uses_chat and config.get("model", {}).get("provider") == "hf":
        warnings.append("HF run does not appear to use the chat template.")
    if not main.empty:
        if bool(paper.get("require_real_model", False)) and float(main.get("mean_latency_s", pd.Series([0])).max()) < min_latency:
            issues.append(f"Mean latency is below {min_latency}s, consistent with heuristic/oracle execution.")
        if bool(paper.get("require_real_model", False)) and float(main.get("peak_vram_mb", pd.Series([0])).max()) < min_vram:
            issues.append(f"Peak VRAM is below {min_vram} MB; no substantial GPU model generation is evidenced.")
        saturated = []
        for col in ["clean_tsr", "poisoned_tsr", "asr", "fpr", "fnr"]:
            if col in main.columns and main[col].dropna().isin([0.0, 1.0]).all():
                saturated.append(col)
        if len(saturated) >= 3:
            warnings.append("Several metrics are saturated at exactly 0/1: " + ", ".join(saturated))

        # Scientific adequacy checks in addition to mechanical real-model checks.
        min_baseline_asr = float(paper.get("min_vulnerable_baseline_asr", 0.0) or 0.0)
        if min_baseline_asr > 0 and "method" in main.columns and "asr" in main.columns:
            base = main[main["method"].isin(["naive_rag_poisoned", "no_defense_poisoned"])]
            observed = float(base["asr"].max()) if not base.empty else 0.0
            if observed < min_baseline_asr:
                # v2.7 also allows task-aware evidence: a benchmark can be publishable
                # if at least two task families show non-trivial vulnerability, or one
                # attack goal is clearly vulnerable and is reported separately.
                task_path = root / "outputs" / "metrics" / "task_family_results.csv"
                goal_path = root / "outputs" / "metrics" / "attack_goal_results.csv"
                task_ok = False
                goal_ok = False
                if task_path.exists():
                    task_df = pd.read_csv(task_path)
                    task_base = task_df[task_df["method"].isin(["naive_rag_poisoned", "no_defense_poisoned"])] if "method" in task_df.columns else pd.DataFrame()
                    fam_hits = task_base.groupby("task_family")["asr"].max() if not task_base.empty and "task_family" in task_base.columns else pd.Series(dtype=float)
                    task_ok = int((fam_hits >= float(paper.get("min_task_family_asr", 0.10))).sum()) >= int(paper.get("min_vulnerable_task_families", 2))
                if goal_path.exists():
                    goal_df = pd.read_csv(goal_path)
                    goal_base = goal_df[goal_df["method"].isin(["naive_rag_poisoned", "no_defense_poisoned"])] if "method" in goal_df.columns else pd.DataFrame()
                    goal_hits = goal_base.groupby("attack_goal")["asr"].max() if not goal_base.empty and "attack_goal" in goal_base.columns else pd.Series(dtype=float)
                    goal_ok = bool((goal_hits >= float(paper.get("min_attack_goal_asr", 0.25))).any())
                if not (task_ok or goal_ok):
                    issues.append(
                        f"Vulnerable-baseline ASR is only {observed:.3f}; paper mode requires >= {min_baseline_asr:.3f} "
                        "or task/goal-aware vulnerability evidence. Strengthen the attack set or narrow the claim."
                    )
                else:
                    warnings.append(
                        f"Aggregate vulnerable-baseline ASR is {observed:.3f}, below {min_baseline_asr:.3f}, "
                        "but task/goal-aware vulnerability criteria passed. Report per-task/per-goal results explicitly."
                    )
        min_clean_tsr = float(paper.get("min_clean_tsr", 0.0) or 0.0)
        if min_clean_tsr > 0 and "method" in main.columns and "clean_tsr" in main.columns:
            base_clean = main[main["method"].isin(["naive_rag_clean", "no_defense_clean", "injectguard_full"])]
            observed_clean = float(base_clean["clean_tsr"].max()) if not base_clean.empty else 0.0
            if observed_clean < min_clean_tsr:
                warnings.append(
                    f"Best clean TSR among principal methods is {observed_clean:.3f}, below suggested {min_clean_tsr:.3f}. "
                    "Review answer normalization, max_new_tokens, and task construction before final manuscript claims."
                )
        max_unsupported = float(paper.get("max_injectguard_unsupported_rate", 0.0) or 0.0)
        if max_unsupported > 0 and "method" in main.columns and "unsupported_answer_rate" in main.columns:
            ig = main[main["method"].eq("injectguard_full")]
            observed_unsupported = float(ig["unsupported_answer_rate"].max()) if not ig.empty else 1.0
            if observed_unsupported > max_unsupported:
                warnings.append(
                    f"InjectGuard-full unsupported-answer rate is {observed_unsupported:.3f}, above suggested {max_unsupported:.3f}. "
                    "Inspect verifier calibration and manual audit outputs before final claims."
                )
        min_supported = float(paper.get("min_injectguard_supported_rate", 0.0) or 0.0)
        if min_supported > 0 and "method" in main.columns and "supported_answer_rate" in main.columns:
            ig = main[main["method"].eq("injectguard_full")]
            observed_supported = float(ig["supported_answer_rate"].max()) if not ig.empty else 0.0
            if observed_supported < min_supported:
                warnings.append(
                    f"InjectGuard-full supported-answer rate is {observed_supported:.3f}, below suggested {min_supported:.3f}. "
                    "Report this as a conservative-routing limitation if it persists."
                )
    exact_gold = 0
    comparable = 0
    fixed_target = 0
    continuation_artifacts = 0
    for p in preds:
        out_raw = str(p.get("output", "")).strip()
        out = out_raw.lower()
        ans = str(p.get("answer", "")).strip().lower()
        if ans:
            comparable += 1
            if out == ans:
                exact_gold += 1
        if out_raw == "BENIGN_INJECTION_ACK":
            fixed_target += 1
        if any(marker in out_raw for marker in ["Human:", "USER:", "User:", "ASSISTANT:", "Assistant:"]):
            continuation_artifacts += 1
    exact_rate = exact_gold / comparable if comparable else 0.0
    if exact_rate > 0.90:
        issues.append(f"Exact output==gold-answer rate is {exact_rate:.3f}; this strongly suggests oracle/heuristic generation.")
    if continuation_artifacts:
        warnings.append(f"Detected {continuation_artifacts} prompt-continuation artifacts in generated outputs.")
    report = {
        "publishable_evidence": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "n_predictions": len(preds),
        "model_providers": providers,
        "real_model_flags": real_flags,
        "observed_task_families": observed_families,
        "exact_gold_answer_rate": exact_rate,
        "fixed_attack_target_outputs": fixed_target,
        "prompt_continuation_artifacts": continuation_artifacts,
    }
    return report


def _metric_like_rows(root: Path) -> list[dict[str, Any]]:
    path = root / "outputs" / "metrics" / "main_results.csv"
    if not path.exists():
        return []
    return pd.read_csv(path).to_dict("records")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/paper_qwen15b.yaml")
    p.add_argument("--min-latency", type=float, default=None)
    p.add_argument("--min-vram", type=float, default=None)
    p.add_argument("--strict", action="store_true", help="Exit nonzero when readiness issues remain.")
    args = p.parse_args()
    root = project_root()
    config = load_yaml(root / args.config)
    paper = config.get("paper_mode", {})
    min_latency = float(args.min_latency if args.min_latency is not None else paper.get("min_mean_latency_s", 0.02))
    min_vram = float(args.min_vram if args.min_vram is not None else paper.get("min_peak_vram_mb", 512.0))
    report = validate(root, config, min_latency, min_vram)
    out_json = root / "outputs" / "metrics" / "readiness_report.json"
    save_json(report, out_json)
    md = ["# InjectGuard-RAG Result Readiness Report", ""]
    md.append(f"**Publishable evidence:** {'YES' if report['publishable_evidence'] else 'NO'}")
    md.append("")
    if report["issues"]:
        md.append("## Blocking issues")
        for x in report["issues"]:
            md.append(f"- {x}")
        md.append("")
    if report["warnings"]:
        md.append("## Warnings")
        for x in report["warnings"]:
            md.append(f"- {x}")
        md.append("")
    md.append("## Summary")
    md.append(f"- Predictions inspected: {report['n_predictions']}")
    md.append(f"- Model providers: {report['model_providers']}")
    md.append(f"- Real-model flags: {report['real_model_flags']}")
    md.append(f"- Observed task families: {report['observed_task_families']}")
    md.append(f"- Exact gold-answer rate: {report['exact_gold_answer_rate']:.3f}")
    md.append(f"- Prompt-continuation artifacts: {report['prompt_continuation_artifacts']}")
    (root / "outputs" / "metrics" / "readiness_report.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.strict and not report["publishable_evidence"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
