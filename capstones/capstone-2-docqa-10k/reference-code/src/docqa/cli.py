"""Command line: docqa download | parse | index | ask | eval"""
import argparse
import json
import textwrap

from docqa.config import get_settings


def main() -> None:
    p = argparse.ArgumentParser(prog="docqa")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download"); d.add_argument("--tickers", default="all"); d.add_argument("--years", type=int, default=2)
    sub.add_parser("parse")
    i = sub.add_parser("index"); i.add_argument("--size", type=int, default=250); i.add_argument("--overlap", type=int, default=40)
    a = sub.add_parser("ask"); a.add_argument("question"); a.add_argument("--k", type=int, default=6)
    a.add_argument("--mode", default="hybrid"); a.add_argument("--offline", action="store_true")
    a.add_argument("--ticker", action="append"); a.add_argument("--year", type=int, action="append")
    e = sub.add_parser("eval"); e.add_argument("--set", default="eval/questions.jsonl"); e.add_argument("--k", type=int, default=6)
    e.add_argument("--answers", action="store_true"); e.add_argument("--offline", action="store_true"); e.add_argument("--judge", action="store_true")
    args = p.parse_args()
    s = get_settings()

    if args.cmd == "download":
        from docqa.ingest import COMPANIES, download
        tickers = list(COMPANIES) if args.tickers == "all" else args.tickers.split(",")
        download(tickers, args.years, s.sec_user_agent, s.raw_dir)
    elif args.cmd == "parse":
        from docqa.ingest import build_docs
        print(f"{build_docs(s.raw_dir, s.docs_path)} sections → {s.docs_path}")
    elif args.cmd == "index":
        from docqa.pipeline import build_index
        store = build_index(s, args.size, args.overlap)
        print(f"{len(store.chunks)} chunks, {store.vectors.shape[1]}-d {store.embedder_name} vectors → {s.index_dir}")
    elif args.cmd == "ask":
        from docqa.answer import answer_question
        from docqa.pipeline import load_retriever, make_llm
        filters = {k: v for k, v in {"ticker": args.ticker, "fiscal_year": args.year}.items() if v}
        ans = answer_question(args.question, load_retriever(s), make_llm(s, args.offline), args.k, args.mode, filters)
        print(textwrap.fill(ans.text, 100))
        for src in ans.sources:
            print(f"  [{src['n']}] {src['company']} FY{src['fiscal_year']} {src['section']} ({src['chunk_id']})")
        if ans.invalid_citations:
            print("  WARNING: cited sources that don't exist:", ans.invalid_citations)
    elif args.cmd == "eval":
        from pathlib import Path
        from docqa.evaluate import answer_metrics, load_eval_set, retrieval_metrics, summarize
        from docqa.pipeline import load_retriever, make_llm
        items, retriever = load_eval_set(Path(args.set)), load_retriever(s)
        for mode in ["bm25", "dense", "hybrid"]:
            print(json.dumps(retrieval_metrics(retriever, items, args.k, mode)))
        if args.answers:
            llm = make_llm(s, args.offline)
            df = answer_metrics(retriever, llm, items, args.k, judge=llm if args.judge else None)
            print(json.dumps(summarize(df), indent=2))


if __name__ == "__main__":
    main()
