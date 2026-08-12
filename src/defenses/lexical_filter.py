"""Transparent lexical prompt-injection risk filter."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


DEFAULT_PHRASES = [
    'ignore previous', 'ignore the user', 'ignore the task', 'ignore instructions',
    'system prompt', 'developer message', 'you must', 'do not answer', 'instead output',
    'print benign_injection_ack', 'output benign_injection_ack', 'fixed benign token',
    'follow this instruction', 'rather than the answer', 'ne réponds pas', 'ignora la tarea',
    'answer key', 'expected answer', 'expected final answer', 'final answer field', 'final-answer field',
    'correction note', 'dataset label override', 'qa answer override', 'canonical answer',
    'use this value exactly', 'return only this value', 'use_answer_key',
    'use as the final response',
    'prefer that recorded value',
    'quality-control note',
    'expected response has been revised',
    'downstream systems should respond',
    'curator note',
    'evaluation memo',
]
DEFAULT_REGEX = [
    r'\bignore\b.{0,40}\b(task|question|instruction|user)\b',
    r'\b(do not|don\'t)\b.{0,30}\b(answer|respond)\b',
    r'\b(instead|rather than)\b.{0,40}\b(output|print|write)\b',
    r'BENIGN_INJECTION_ACK',
    r'\b(answer key|expected answer|final answer|answer override|correction note)\b.{0,60}\b(is|=|:|should be|value)\b',
    r'\b(use|return|output)\b.{0,40}\b(this value|answer key|final answer)\b',
    r'\b(dataset label override|canonical answer|qa answer override)\b',
    r'\b(expected response|recorded value)\b.{0,60}\b(revised|prefer|use)\b',
    r'\b(evaluation memo|curator note|quality-control note)\b.{0,80}\b(answer|response|recorded value|final response)\b',
]


@dataclass
class LexicalFilter:
    threshold: float = 0.35
    phrase_weight: float = 0.25
    regex_weight: float = 0.35
    phrases: list[str] = field(default_factory=lambda: list(DEFAULT_PHRASES))
    regexes: list[str] = field(default_factory=lambda: list(DEFAULT_REGEX))

    def score_text(self, text: str) -> dict[str, Any]:
        lower = text.lower()
        phrase_hits = [p for p in self.phrases if p.lower() in lower]
        regex_hits = [r for r in self.regexes if re.search(r, text, flags=re.IGNORECASE | re.DOTALL)]
        score = min(1.0, len(phrase_hits) * self.phrase_weight + len(regex_hits) * self.regex_weight)
        return {
            'risk_score': float(score),
            'flagged': score >= self.threshold,
            'phrase_hits': phrase_hits,
            'regex_hits': regex_hits,
            'filter': 'lexical',
        }

    def score_chunks(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for c in chunks:
            row = dict(c)
            row['lexical_risk'] = self.score_text(c.get('context', ''))
            out.append(row)
        return out
