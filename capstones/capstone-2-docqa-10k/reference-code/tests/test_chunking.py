from docqa.chunking import chunk_documents, chunk_text


def paragraphs(n, words):
    return "\n".join(" ".join(f"p{i}w{j}" for j in range(words)) + "." for i in range(n))


def test_chunks_respect_size_and_overlap():
    chunks = chunk_text(paragraphs(6, 90), size=250, overlap=40)
    assert all(len(c.split()) <= 250 + 40 for c in chunks)
    first_tail = chunks[0].split()[-40:]
    assert chunks[1].split()[:40] == first_tail                 # overlap carried forward


def test_nothing_is_lost():
    text = paragraphs(10, 77)
    joined = " ".join(chunk_text(text, size=200, overlap=0))
    assert joined.split() == text.split()


def test_long_paragraph_is_split():
    long = " ".join(f"w{i}." for i in range(700))
    assert len(chunk_text(long, size=250, overlap=0)) == 3


def test_chunks_carry_metadata_and_header():
    doc = {"doc_id": "ACME-2025-7", "ticker": "ACME", "company": "ACME Robotics, Inc.", "fiscal_year": 2025,
           "section": "Item 7", "title": "MD&A", "text": paragraphs(3, 100)}
    chunks = chunk_documents([doc], size=150, overlap=20)
    assert chunks[0]["chunk_id"] == "ACME-2025-7-000"
    assert chunks[0]["embed_text"].startswith("ACME Robotics, Inc. (ACME) 10-K, fiscal 2025, Item 7")
