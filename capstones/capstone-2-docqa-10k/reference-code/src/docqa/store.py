"""A small vector store: a matrix of normalized vectors plus a table of chunk metadata.
Brute-force cosine search is exact and fast enough for tens of thousands of chunks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


class VectorStore:
    def __init__(self, vectors: np.ndarray, chunks: pd.DataFrame, embedder_name: str):
        assert len(vectors) == len(chunks), "one vector per chunk"
        self.vectors = vectors.astype(np.float32)
        self.chunks = chunks.reset_index(drop=True)
        self.embedder_name = embedder_name

    def mask(self, filters: dict | None) -> np.ndarray:
        keep = np.ones(len(self.chunks), dtype=bool)
        for col, wanted in (filters or {}).items():
            wanted = wanted if isinstance(wanted, (list, tuple, set)) else [wanted]
            keep &= self.chunks[col].isin(wanted).to_numpy()
        return keep

    def search(self, query_vector: np.ndarray, k: int = 5, filters: dict | None = None) -> list[tuple[int, float]]:
        scores = self.vectors @ query_vector.ravel()      # cosine similarity: vectors are unit length
        scores[~self.mask(filters)] = -np.inf
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top if np.isfinite(scores[i])]

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self.vectors)
        self.chunks.to_parquet(path / "chunks.parquet", index=False)
        (path / "store.json").write_text(json.dumps({"embedder": self.embedder_name, "n": len(self.chunks),
                                                     "dim": int(self.vectors.shape[1])}))

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        meta = json.loads((path / "store.json").read_text())
        return cls(np.load(path / "vectors.npy"), pd.read_parquet(path / "chunks.parquet"), meta["embedder"])
