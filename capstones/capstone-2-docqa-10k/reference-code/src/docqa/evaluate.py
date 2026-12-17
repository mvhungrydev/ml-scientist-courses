"""Measure retrieval and answer quality against a hand-written evaluation set."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from docqa.answer import answer_question

JUDGE_PROMPT = """You check whether an answer is fully supported by its sources.
Reply with JSON only: {"supported": true or false, "unsupported_claims": ["..."]}.
A claim is supported only if the sources state it; numbers must match exactly."""


def load_eval_set(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def is_relevant(chunk: dict, item: dict) -> bool:
    """A retrieved chunk counts as relevant if it comes from an expected company, year and section."""
    ok = chunk["ticker"] in item["tickers"]
    if item.get("fiscal_years"):
        ok = ok and int(chunk["fiscal_year"]) in item["fiscal_years"]
    if item.get("sections"):
        ok = ok and chunk["section"] in item["sections"]
    return ok


def retrieval_metrics(retriever, items: list[dict], k: int = 6, mode: str = "hybrid") -> dict:
    hits_at_k, reciprocal_ranks, coverage = [], [], []
    for item in (i for i in items if i["answerable"]):
        hits = retriever.search(item["question"], k=k, mode=mode)
        relevant = [is_relevant(h.chunk, item) for h in hits]
        hits_at_k.append(any(relevant))
        reciprocal_ranks.append(next((1 / r for r, ok in enumerate(relevant, 1) if ok), 0.0))
        # multi-company questions need evidence for EACH company
        found = {h.chunk["ticker"] for h, ok in zip(hits, relevant) if ok}
        coverage.append(len(found) / len(item["tickers"]))
    return {"mode": mode, "k": k, f"hit@{k}": round(float(np.mean(hits_at_k)), 3),
            "MRR": round(float(np.mean(reciprocal_ranks)), 3), "company_coverage": round(float(np.mean(coverage)), 3)}


def _norm(s: str) -> str:
    return re.sub(r"[\s,]+", " ", s.lower()).strip()


def answer_metrics(retriever, llm, items: list[dict], k: int = 6, mode: str = "hybrid", judge=None) -> pd.DataFrame:
    rows = []
    for item in items:
        ans = answer_question(item["question"], retriever, llm, k=k, mode=mode)
        facts = item.get("answer_facts", [])
        row = {"id": item["id"], "answerable": item["answerable"], "answered": ans.answered,
               "correct_refusal": (not item["answerable"]) and not ans.answered,
               "fact_recall": (np.mean([_norm(f) in _norm(ans.text) for f in facts]) if facts and ans.answered else np.nan),
               "invalid_citations": len(ans.invalid_citations), "uncited_sentences": ans.uncited_sentences}
        if judge is not None and ans.answered:
            sources = "\n\n".join(f"[{s['n']}] {s['text']}" for s in ans.sources)
            verdict = judge.complete(JUDGE_PROMPT, f"Sources:\n{sources}\n\nAnswer:\n{ans.text}")
            try:
                row["supported"] = bool(json.loads(verdict[verdict.find("{"):verdict.rfind("}") + 1])["supported"])
            except (ValueError, KeyError):
                row["supported"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    answerable, unanswerable = df[df["answerable"]], df[~df["answerable"]]
    summary = {
        "answered_when_answerable": round(float(answerable["answered"].mean()), 3) if len(answerable) else None,
        "refused_when_unanswerable": round(float(unanswerable["correct_refusal"].mean()), 3) if len(unanswerable) else None,
        "fact_recall": round(float(answerable["fact_recall"].mean()), 3) if answerable["fact_recall"].notna().any() else None,
        "invalid_citations": int(df["invalid_citations"].sum()),
        "uncited_sentences": int(df["uncited_sentences"].sum()),
    }
    if "supported" in df:
        summary["judge_supported"] = round(float(df["supported"].mean()), 3)
    return summary
