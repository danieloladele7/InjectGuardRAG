"""Optional dense retriever using sentence-transformers and FAISS/sklearn."""
from __future__ import annotations

from typing import Any

import numpy as np


class DenseRetriever:
    def __init__(self, docs: list[dict[str, Any]], model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'):
        self.docs = docs
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise RuntimeError('sentence-transformers is required for dense retrieval.') from exc
        self.model = SentenceTransformer(model_name)
        texts = [d.get('context', '') for d in docs]
        self.emb = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = np.dot(self.emb, q)
        order = np.argsort(-scores)[:top_k]
        out = []
        for rank, idx in enumerate(order, start=1):
            row = dict(self.docs[int(idx)])
            row['retrieval_rank'] = rank
            row['retrieval_score'] = float(scores[int(idx)])
            out.append(row)
        return out
