"""Keyword (BM25), semantic (dense vectors) and hybrid retrieval over the same chunks."""
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

TOKEN_PATTERN = r"(?u)\b[\w$%]+(?:[.,]\d+)*%?"   # keeps "$1.86", "41.2%", "10-K" parts, tickers


class BM25:
    """Okapi BM25: TF-IDF's better-behaved cousin, the standard keyword ranking function."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.vectorizer = CountVectorizer(lowercase=True, token_pattern=TOKEN_PATTERN, stop_words="english")
        tf = self.vectorizer.fit_transform(texts).tocsc().astype(np.float32)
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        n_docs = tf.shape[0]
        df = np.diff(tf.indptr)                                   # documents containing each term
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = k1 * (1 - b + b * doc_len / doc_len.mean())
        # pre-compute each (doc, term) BM25 weight once; a query just sums its terms' columns
        tf = tf.tocoo()
        weights = tf.data * (k1 + 1) / (tf.data + norm[tf.row]) * self.idf[tf.col]
        from scipy.sparse import csc_matrix
        self.weights = csc_matrix((weights, (tf.row, tf.col)), shape=tf.shape)

    def scores(self, query: str) -> np.ndarray:
        q = self.vectorizer.transform([query])
        return np.asarray(self.weights[:, q.indices].sum(axis=1)).ravel()


@dataclass
class Hit:
    index: int
    score: float
    chunk: dict


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Combine ranked lists: each item scores sum(1 / (k + rank)). Uses ranks only, so it doesn't matter
    that BM25 scores and cosine similarities live on completely different scales."""
    fused = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


class Retriever:
    def __init__(self, store, embedder, bm25: BM25 | None = None):
        self.store, self.embedder = store, embedder
        self.bm25 = bm25 or BM25(store.chunks["embed_text"].tolist())

    def _bm25(self, query, k, filters):
        scores = self.bm25.scores(query)
        scores[~self.store.mask(filters)] = -np.inf
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if np.isfinite(scores[i]) and scores[i] > 0]

    def _dense(self, query, k, filters):
        return self.store.search(self.embedder.embed([query])[0], k, filters)

    def search(self, query: str, k: int = 5, mode: str = "hybrid", filters: dict | None = None,
               candidates: int = 50) -> list[Hit]:
        if mode == "bm25":
            ranked = self._bm25(query, k, filters)
        elif mode == "dense":
            ranked = self._dense(query, k, filters)
        elif mode == "hybrid":
            lists = [[i for i, _ in self._bm25(query, candidates, filters)],
                     [i for i, _ in self._dense(query, candidates, filters)]]
            ranked = reciprocal_rank_fusion(lists)[:k]
        else:
            raise ValueError(f"unknown mode {mode!r}")
        return [Hit(i, s, self.store.chunks.iloc[i].to_dict()) for i, s in ranked]
