import math
from typing import Dict, List, Tuple
from backend.app.utils.helpers import tokenize_simple


class BM25Retriever:
    def __init__(self):
        self._chunk_ids: List[str] = []
        self._corpus_tokens: List[List[str]] = []
        self._bm25 = None

    def fit(self, chunk_ids: List[str], texts: List[str]) -> None:
        self._chunk_ids = list(chunk_ids)
        self._corpus_tokens = [tokenize_simple(t) for t in texts]
        self._bm25 = None
        if not self._corpus_tokens:
            return
        try:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(self._corpus_tokens)
        except Exception:
            self._bm25 = None

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        if not self._chunk_ids:
            return []
        q_tokens = tokenize_simple(query)
        if not q_tokens:
            return [(cid, 0.0) for cid in self._chunk_ids[:top_k]]

        if self._bm25 is not None:
            scores = self._bm25.get_scores(q_tokens)
            pairs = sorted(zip(self._chunk_ids, [float(s) for s in scores]), key=lambda x: x[1], reverse=True)
            return pairs[:top_k]

        # Pure-Python Okapi BM25 fallback
        n_docs = len(self._corpus_tokens)
        avg_dl = sum(len(d) for d in self._corpus_tokens) / max(1, n_docs)
        df: Dict[str, int] = {}
        for doc in self._corpus_tokens:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        k1, b = 1.5, 0.75
        scored = []
        for cid, doc in zip(self._chunk_ids, self._corpus_tokens):
            dl = len(doc) or 1
            tf_map: Dict[str, int] = {}
            for t in doc:
                tf_map[t] = tf_map.get(t, 0) + 1
            score = 0.0
            for qt in q_tokens:
                freq = df.get(qt, 0)
                if freq == 0:
                    continue
                idf = math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
                tf = tf_map.get(qt, 0)
                score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))))
            scored.append((cid, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
