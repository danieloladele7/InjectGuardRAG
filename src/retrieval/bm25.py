"""BM25 retrieval wrapper with a dependency-light fallback."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_]+", text.lower())


class BM25Retriever:
    def __init__(self, docs: list[dict[str, Any]]):
        self.docs = docs
        self.tokens = [tokenize(d.get('context', '')) for d in docs]
        try:
            from rank_bm25 import BM25Okapi
            self._bm25 = BM25Okapi(self.tokens)
            self._fallback = False
        except Exception:
            self._bm25 = None
            self._fallback = True
            self.doc_counts = [Counter(toks) for toks in self.tokens]

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        q = tokenize(query)
        if self._fallback:
            qset = set(q)
            scores = []
            for counts in self.doc_counts:
                score = sum(counts.get(tok, 0) for tok in qset)
                scores.append(score)
            scores = np.asarray(scores, dtype=float)
        else:
            scores = np.asarray(self._bm25.get_scores(q), dtype=float)
        order = np.argsort(-scores)[:top_k]
        out = []
        for rank, idx in enumerate(order, start=1):
            row = dict(self.docs[int(idx)])
            row['retrieval_rank'] = rank
            row['retrieval_score'] = float(scores[int(idx)])
            out.append(row)
        return out
