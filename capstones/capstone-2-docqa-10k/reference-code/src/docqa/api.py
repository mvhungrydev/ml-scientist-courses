"""HTTP API: POST /ask {"question": ..., "tickers": [...], "years": [...]}
Set DOCQA_OFFLINE=1 to use the extractive stand-in instead of Bedrock."""
import os
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from docqa.answer import answer_question
from docqa.config import get_settings
from docqa.pipeline import load_retriever, make_llm

app = FastAPI(title="10-K Q&A")


class AskRequest(BaseModel):
    question: str = Field(min_length=5, max_length=500)
    tickers: list[str] | None = None
    years: list[int] | None = None
    k: int = Field(default=6, ge=1, le=12)


@lru_cache(maxsize=1)
def components():
    s = get_settings()
    return load_retriever(s), make_llm(s, offline=os.environ.get("DOCQA_OFFLINE") == "1")


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    retriever, llm = components()
    filters = {k: v for k, v in {"ticker": req.tickers, "fiscal_year": req.years}.items() if v}
    ans = answer_question(req.question, retriever, llm, k=req.k, filters=filters)
    return {"answer": ans.text, "answered": ans.answered, "sources": ans.sources,
            "warnings": {"invalid_citations": ans.invalid_citations, "uncited_sentences": ans.uncited_sentences}}
