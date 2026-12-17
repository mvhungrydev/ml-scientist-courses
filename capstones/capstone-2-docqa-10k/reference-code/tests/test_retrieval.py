import numpy as np
import pandas as pd

from docqa.embed import LSAEmbedder
from docqa.retrieve import BM25, Retriever, reciprocal_rank_fusion
from docqa.store import VectorStore

TEXTS = [
    "Total revenue grew 24% to $1.86 billion driven by robot unit sales.",
    "We rely on a single supplier in Taiwan for vision processors.",
    "Gross margin declined to 41.2% because of higher component costs.",
    "Our two largest customers accounted for 38% of revenue.",
    "We had approximately 4,200 full-time employees at year end.",
    "Subscription software revenue reached $410 million, up 45%.",
]


def make_store():
    chunks = pd.DataFrame({"chunk_id": [f"c{i}" for i in range(6)], "ticker": ["A", "A", "A", "B", "B", "B"],
                           "fiscal_year": 2025, "embed_text": TEXTS, "text": TEXTS})
    emb = LSAEmbedder(dim=4)
    emb.pipeline = None
    vectors = np.eye(6, dtype=np.float32)                       # orthogonal toy vectors
    return VectorStore(vectors, chunks, "toy")


def test_bm25_finds_exact_terms():
    bm25 = BM25(TEXTS)
    assert int(np.argmax(bm25.scores("supplier Taiwan"))) == 1
    assert int(np.argmax(bm25.scores("gross margin 41.2%"))) == 2


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    assert fused[0][0] in (1, 3) and {i for i, _ in fused} == {1, 2, 3, 4}
    assert dict(fused)[1] > dict(fused)[2]


def test_store_search_and_filters():
    store = make_store()
    hits = store.search(np.eye(6, dtype=np.float32)[4], k=2)
    assert hits[0][0] == 4 and abs(hits[0][1] - 1.0) < 1e-6
    hits = store.search(np.eye(6, dtype=np.float32)[4], k=6, filters={"ticker": "A"})
    assert {i for i, _ in hits} <= {0, 1, 2}


def test_store_round_trip(tmp_path):
    store = make_store()
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert np.allclose(loaded.vectors, store.vectors) and loaded.chunks.equals(store.chunks)


def test_hybrid_retriever_end_to_end():
    chunks = pd.DataFrame({"chunk_id": [f"c{i}" for i in range(6)], "ticker": "A", "fiscal_year": 2025,
                           "company": "ACME", "section": "Item 7", "title": "MD&A",
                           "embed_text": TEXTS * 1, "text": TEXTS})
    emb = LSAEmbedder(dim=3).fit(TEXTS * 3)
    store = VectorStore(emb.embed(TEXTS), chunks, "lsa")
    hits = Retriever(store, emb).search("Who supplies the vision processors?", k=3, mode="hybrid")
    assert hits[0].chunk["chunk_id"] == "c1"
