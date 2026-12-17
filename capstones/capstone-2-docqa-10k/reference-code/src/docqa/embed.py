"""Turn text into vectors. Two interchangeable embedders share one interface:
- LSAEmbedder: local, free, no network — TF-IDF + truncated SVD (Courses 7 and 15). Good for development.
- TitanEmbedder: Amazon Titan Text Embeddings v2 on Bedrock — a real neural embedding model."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.clip(norms, 1e-12, None)).astype(np.float32)


class LSAEmbedder:
    name = "lsa"

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.pipeline = None

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        n_components = min(self.dim, len(texts) - 1)
        self.pipeline = make_pipeline(
            TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.5),
            TruncatedSVD(n_components=n_components, random_state=0),
            Normalizer(),
        ).fit(texts)
        self.dim = n_components
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        return normalize(self.pipeline.transform(texts))

    def save(self, path: Path) -> None:
        joblib.dump(self.pipeline, path / "lsa.joblib")

    @classmethod
    def load(cls, path: Path) -> "LSAEmbedder":
        emb = cls()
        emb.pipeline = joblib.load(path / "lsa.joblib")
        emb.dim = emb.pipeline[-2].n_components
        return emb


class TitanEmbedder:
    name = "titan"

    def __init__(self, model_id: str, dimensions: int = 512, region: str = "us-east-1",
                 cache_path: Path | None = None, client=None, max_workers: int = 8):
        import boto3
        self.model_id, self.dim = model_id, dimensions
        self.client = client or boto3.client("bedrock-runtime", region_name=region)
        self.cache_path, self.max_workers = cache_path, max_workers
        self.cache = {}
        if cache_path and cache_path.exists():
            with cache_path.open() as f:
                self.cache = {k: v for k, v in (json.loads(line) for line in f)}

    def fit(self, texts: list[str]) -> "TitanEmbedder":
        return self                                       # nothing to learn: the model is pre-trained

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_id}|{self.dim}|{text}".encode()).hexdigest()

    def _embed_one(self, text: str) -> list[float]:
        body = json.dumps({"inputText": text[:30000], "dimensions": self.dim, "normalize": True})
        resp = self.client.invoke_model(modelId=self.model_id, body=body,
                                        contentType="application/json", accept="application/json")
        return json.loads(resp["body"].read())["embedding"]

    def embed(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        missing = list({k: t for k, t in zip(keys, texts) if k not in self.cache}.items())   # unique, uncached
        if missing:
            with ThreadPoolExecutor(self.max_workers) as pool:
                vectors = list(pool.map(self._embed_one, [t for _, t in missing]))
            new = dict(zip([k for k, _ in missing], vectors))
            self.cache.update(new)
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a") as f:
                    for k, v in new.items():
                        f.write(json.dumps([k, v]) + "\n")
        return normalize(np.array([self.cache[k] for k in keys], dtype=np.float32))

    def save(self, path: Path) -> None:
        (path / "titan.json").write_text(json.dumps({"model_id": self.model_id, "dimensions": self.dim}))
