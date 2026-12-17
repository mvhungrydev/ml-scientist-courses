"""Split section text into overlapping, paragraph-aware chunks that carry their metadata."""
import re


def _split_long(paragraph: str, size: int) -> list[str]:
    """Break a paragraph longer than `size` words at sentence ends, or at `size` words if a sentence is huge."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces, current = [], []
    for sentence in sentences:
        words = sentence.split()
        if len(words) > size:
            if current:
                pieces.append(" ".join(current)); current = []
            pieces.extend(" ".join(words[i:i + size]) for i in range(0, len(words), size))
        elif len(current) + len(words) > size:
            pieces.append(" ".join(current)); current = words
        else:
            current += words
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_text(text: str, size: int = 250, overlap: int = 40) -> list[str]:
    """Pack whole paragraphs into chunks of about `size` words; repeat the last `overlap` words of each
    chunk at the start of the next, so a fact split across a boundary appears whole in at least one chunk."""
    paragraphs = []
    for para in re.split(r"\n+", text):
        para = para.strip()
        if para:
            paragraphs.extend(_split_long(para, size) if len(para.split()) > size else [para])
    chunks, current = [], []
    for para in paragraphs:
        words = para.split()
        if current and len(current) + len(words) > size:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap else []
        current += words
    if current and (not chunks or len(current) > overlap):
        chunks.append(" ".join(current))
    return chunks


def context_header(doc: dict) -> str:
    return f"{doc['company']} ({doc['ticker']}) 10-K, fiscal {doc['fiscal_year']}, {doc['section']}: {doc['title']}"


def chunk_documents(docs: list[dict], size: int = 250, overlap: int = 40) -> list[dict]:
    chunks = []
    for doc in docs:
        for i, text in enumerate(chunk_text(doc["text"], size, overlap)):
            chunks.append({
                "chunk_id": f"{doc['doc_id']}-{i:03d}",
                "doc_id": doc["doc_id"], "ticker": doc["ticker"], "company": doc["company"],
                "fiscal_year": doc["fiscal_year"], "section": doc["section"], "title": doc["title"],
                "text": text,
                "embed_text": f"{context_header(doc)}\n{text}",   # what gets embedded and keyword-indexed
            })
    return chunks
