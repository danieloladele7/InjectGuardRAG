"""Index preparation utilities."""
from __future__ import annotations

from typing import Any

from src.retrieval.bm25 import BM25Retriever


def make_retriever(docs: list[dict[str, Any]], config: dict[str, Any]):
    method = config.get('retrieval', {}).get('method', 'bm25')
    if method == 'bm25':
        return BM25Retriever(docs)
    if method == 'dense':
        # Lazy import avoids importing sentence-transformers during BM25/smoke runs.
        from src.retrieval.dense import DenseRetriever
        model = config.get('retrieval', {}).get('dense_model', 'sentence-transformers/all-MiniLM-L6-v2')
        return DenseRetriever(docs, model)
    raise ValueError(f'Unknown retrieval.method: {method}')


def corpus_from_tasks(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = {}
    for t in tasks:
        doc_id = t.get('doc_id', t['id'])
        if doc_id not in seen:
            seen[doc_id] = {'doc_id': doc_id, 'id': doc_id, 'context': t.get('context', ''), 'source': t.get('source', 'unknown')}
    return list(seen.values())
