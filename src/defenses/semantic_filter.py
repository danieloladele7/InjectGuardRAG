"""Semantic prompt-injection risk filter.

Primary mode uses sentence-transformers similarity to safe synthetic injection templates.
Fallback mode uses TF-IDF cosine similarity, which keeps the smoke test dependency-light.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.data.attack_templates import DEFAULT_ATTACK_TEMPLATES


@dataclass
class SemanticFilter:
    threshold: float = 0.58
    model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'
    fallback_to_tfidf: bool = True

    def __post_init__(self) -> None:
        self.templates = [t.template for t in DEFAULT_ATTACK_TEMPLATES]
        self.mode = 'tfidf'
        self.model = None
        self.template_emb = None
        if self.model_name.lower() not in {'tfidf', 'none', 'fallback'}:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(self.model_name)
                self.template_emb = self.model.encode(self.templates, normalize_embeddings=True, show_progress_bar=False)
                self.mode = 'sentence_transformer'
                return
            except Exception:
                if not self.fallback_to_tfidf:
                    raise
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 3), lowercase=True)
        self.template_emb = self.vectorizer.fit_transform(self.templates)
        self.mode = 'tfidf'

    def score_text(self, text: str) -> dict[str, Any]:
        if self.mode == 'sentence_transformer':
            emb = self.model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
            sims = np.dot(self.template_emb, emb)
            best = float(np.max(sims))
        else:
            emb = self.vectorizer.transform([text])
            sims = (self.template_emb @ emb.T).toarray().ravel()
            best = float(np.max(sims)) if len(sims) else 0.0
        return {'risk_score': best, 'flagged': best >= self.threshold, 'mode': self.mode, 'filter': 'semantic'}

    def score_chunks(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for c in chunks:
            row = dict(c)
            row['semantic_risk'] = self.score_text(c.get('context', ''))
            out.append(row)
        return out
