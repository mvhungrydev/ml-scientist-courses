"""Download 10-K filings from SEC EDGAR and turn them into clean, sectioned text."""
import json
import re
import time
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup

COMPANIES = {  # ticker: (CIK, name)
    "AAPL": (320193, "Apple Inc."),
    "MSFT": (789019, "Microsoft Corporation"),
    "AMZN": (1018724, "Amazon.com, Inc."),
    "GOOGL": (1652044, "Alphabet Inc."),
    "META": (1326801, "Meta Platforms, Inc."),
    "NVDA": (1045810, "NVIDIA Corporation"),
    "JPM": (19617, "JPMorgan Chase & Co."),
    "V": (1403161, "Visa Inc."),
    "KO": (21344, "The Coca-Cola Company"),
    "WMT": (104169, "Walmart Inc."),
}

ITEM_TITLES = {
    "1": "Business", "1A": "Risk Factors", "1B": "Unresolved Staff Comments", "1C": "Cybersecurity",
    "2": "Properties", "3": "Legal Proceedings", "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity", "6": "[Reserved]",
    "7": "Management's Discussion and Analysis", "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data", "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures", "9B": "Other Information", "9C": "Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance", "11": "Executive Compensation",
    "12": "Security Ownership", "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services", "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}
ITEM_HEADING = re.compile(r"^\s*item\s*(1[0-6]|[1-9][abc]?)\s*[\.:\-—–]?\s*(.*)$", re.IGNORECASE)


# --- Download -----------------------------------------------------------------
def _get(url: str, user_agent: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def list_10k_filings(cik: int, user_agent: str) -> list[dict]:
    """Recent 10-K filings for a company, newest first, from EDGAR's submissions API."""
    data = json.loads(_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", user_agent))
    recent = data["filings"]["recent"]
    filings = []
    for form, acc, doc, period in zip(recent["form"], recent["accessionNumber"],
                                      recent["primaryDocument"], recent["reportDate"]):
        if form == "10-K":
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"
            filings.append({"accession": acc, "period": period, "url": url})
    return filings


def download(tickers: list[str], years: int, user_agent: str, raw_dir: Path) -> list[Path]:
    if "@" not in user_agent:
        raise ValueError("SEC requires a User-Agent with contact details, e.g. 'Your Name you@example.com'")
    raw_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for ticker in tickers:
        cik, _ = COMPANIES[ticker]
        for filing in list_10k_filings(cik, user_agent)[:years]:
            path = raw_dir / f"{ticker}_{filing['period'][:4]}.htm"
            if not path.exists():
                path.write_bytes(_get(filing["url"], user_agent))
                time.sleep(0.2)                       # SEC asks for at most 10 requests per second
            saved.append(path)
            print(f"{ticker} {filing['period']} → {path}")
    return saved


# --- Parse --------------------------------------------------------------------
def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        tag.decompose()                               # hidden inline-XBRL data, not readable text
    for tag in soup.find_all(["ix:header"]):
        tag.decompose()
    text = soup.get_text("\n")
    text = text.replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line and not re.fullmatch(r"(page )?\d{1,3}|table of contents", line, re.I)]
    return "\n".join(lines)


def split_items(text: str) -> list[dict]:
    """Split a 10-K's text into its Items. The table of contents lists every item first, so for each
    item we keep the LAST short heading line that names it: the real section, after the contents."""
    lines = text.splitlines()
    last_heading = {}
    for i, line in enumerate(lines):
        m = ITEM_HEADING.match(line)
        if m and len(line) < 120:
            last_heading[m.group(1).upper()] = i
    starts = sorted((i, item) for item, i in last_heading.items())
    sections = []
    for (start, item), nxt in zip(starts, starts[1:] + [(len(lines), None)]):
        body = "\n".join(lines[start + 1:nxt[0]]).strip()
        if len(body.split()) >= 30:                   # skip empty or "Not applicable." items
            sections.append({"item": item, "title": ITEM_TITLES.get(item, ""), "text": body})
    return sections


def parse_filing(path: Path) -> list[dict]:
    ticker, year = path.stem.split("_")
    name = COMPANIES.get(ticker, (None, ticker))[1]
    text = html_to_text(path.read_text(errors="ignore"))
    return [{"doc_id": f"{ticker}-{year}-{s['item']}", "ticker": ticker, "company": name,
             "fiscal_year": int(year), "section": f"Item {s['item']}", "title": s["title"], "text": s["text"]}
            for s in split_items(text)]


def build_docs(raw_dir: Path, docs_path: Path) -> int:
    n = 0
    with docs_path.open("w") as f:
        for path in sorted(raw_dir.glob("*.htm")):
            sections = parse_filing(path)
            if not sections:
                print(f"WARNING: no Items found in {path.name}")
            for doc in sections:
                f.write(json.dumps(doc) + "\n")
                n += 1
    return n
