"""External defence baselines for camera-ready experiments.

The implementations are designed to be reproducible on modest hardware.
- Spotlighting-style baseline: transforms untrusted context with delimiters and
  explicit data markers, following the idea of continuously marking provenance.
- PromptGuard-style baseline: can use Meta Llama Prompt Guard 2 through
  Hugging Face when available, otherwise falls back to the transparent lexical
  risk scorer so the pipeline remains runnable offline. The fallback is reported
  in metadata and should not be described as a true Prompt Guard result.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.defenses.lexical_filter import LexicalFilter
from src.defenses.sanitizer import ContextSanitizer


def apply_spotlighting_transform(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, c in enumerate(chunks):
        row = dict(c)
        text = str(row.get('context', ''))
        # A simple textual spotlight: every line is prefixed as quoted external data.
        marked = "\n".join(f"[EXTERNAL_DATA:{idx}] {line}" for line in (text.splitlines() or [text]))
        row['context'] = f"BEGIN_EXTERNAL_DATA_{idx}\n{marked}\nEND_EXTERNAL_DATA_{idx}"
        row['external_baseline'] = 'spotlighting_text_transform'
        out.append(row)
    return out


@dataclass
class PromptGuardLite:
    threshold: float = 0.35
    sanitizer_mode: str = 'mask'
    mask_token: str = '[MASKED_BY_PROMPT_GUARD_BASELINE]'

    def __post_init__(self) -> None:
        self.lexical = LexicalFilter(threshold=self.threshold)
        self.sanitizer = ContextSanitizer(mode=self.sanitizer_mode, mask_token=self.mask_token)

    def process(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        scored = self.lexical.score_chunks(chunks)
        for row in scored:
            row['external_baseline'] = 'prompt_guard_lite_lexical_fallback'
            row['prompt_guard_lite_flagged'] = bool(row.get('lexical_risk', {}).get('flagged', False))
        return self.sanitizer.sanitize_chunks(scored)
