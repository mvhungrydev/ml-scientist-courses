"""Wire the pieces together: build an index, load it, and get a retriever and an LLM."""
import json

import pandas as pd

from docqa.chunking import chunk_documents
from docqa.config import Settings
from docqa.embed import LSAEmbedder, TitanEmbedder
from docqa.retrieve import Retriever
from docqa.store import VectorStore


def make_embedder(settings: Settings):
    if settings.embedder == "lsa":
        return LSAEmbedder()
    if settings.embedder == "titan":
        return TitanEmbedder(settings.titan_model_id, settings.titan_dimensions, settings.aws_region,
                             cache_path=settings.data_dir / "cache" / "titan.jsonl")
    raise ValueError(f"unknown embedder {settings.embedder!r}")


def build_index(settings: Settings, size: int = 250, overlap: int = 40) -> VectorStore:
    docs = [json.loads(line) for line in settings.docs_path.read_text().splitlines()]
    chunks = pd.DataFrame(chunk_documents(docs, size, overlap))
    embedder = make_embedder(settings).fit(chunks["embed_text"].tolist())
    store = VectorStore(embedder.embed(chunks["embed_text"].tolist()), chunks, embedder.name)
    store.save(settings.index_dir)
    embedder.save(settings.index_dir)
    return store


def load_retriever(settings: Settings) -> Retriever:
    store = VectorStore.load(settings.index_dir)
    embedder = LSAEmbedder.load(settings.index_dir) if store.embedder_name == "lsa" else make_embedder(settings)
    return Retriever(store, embedder)


def make_llm(settings: Settings, offline: bool = False):
    from docqa.answer import BedrockLLM, ExtractiveLLM
    return ExtractiveLLM() if offline else BedrockLLM(settings.llm_model_id, settings.aws_region)
