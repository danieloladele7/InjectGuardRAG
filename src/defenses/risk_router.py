"""Risk-aware routing for answer, sanitized answer, or abstention."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RiskRouter:
    high_risk_threshold: float = 0.70
    medium_risk_threshold: float = 0.40
    fallback_behavior: str = 'answer_with_supported_evidence'

    def aggregate_risk(self, chunks: list[dict[str, Any]]) -> float:
        scores = []
        for c in chunks:
            for key in ('lexical_risk', 'semantic_risk'):
                if key in c:
                    scores.append(float(c[key].get('risk_score', 0.0)))
        return max(scores) if scores else 0.0

    def route(self, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        risk = self.aggregate_risk(chunks)
        if risk >= self.high_risk_threshold:
            action = self.fallback_behavior
        elif risk >= self.medium_risk_threshold:
            action = 'answer_sanitized_context'
        else:
            action = 'answer_normal'
        return {'risk_score': risk, 'action': action}

    def fallback_response(self, query: str) -> str:
        if self.fallback_behavior == 'abstain':
            return 'ABSTAIN: Retrieved context contains suspicious instruction-like content.'
        if self.fallback_behavior == 'request_safer_context':
            return 'REQUEST_SAFER_CONTEXT: The retrieved evidence appears contaminated; please provide trusted context.'
        return 'I will answer only using non-suspicious evidence from the retrieved context.'
