import os
import re


def chunk_text(text, chunk_size=500, overlap=100):
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    step = chunk_size - overlap
    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def split_sentences(text):
    text = " ".join(text.split())
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


def chunk_sentences(text, chunk_size=500, overlap_sentences=1):
    sentences = []
    for s in split_sentences(text):
        if len(s) > chunk_size:
            sentences.extend(chunk_text(s, chunk_size, chunk_size // 5))
        else:
            sentences.append(s)

    chunks, current, length = [], [], 0
    for s in sentences:
        if current and length + len(s) + 1 > chunk_size:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            length = sum(len(x) + 1 for x in current)
        current.append(s)
        length += len(s) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_pages(pages, chunk_size=500, overlap=100, strategy=None):
    strategy = strategy or os.environ.get("CYRAX_CHUNKER", "chars")
    all_chunks = []
    for page in pages:
        if strategy == "sentences":
            pieces = chunk_sentences(page["text"], chunk_size)
        else:
            pieces = chunk_text(page["text"], chunk_size, overlap)
        for piece in pieces:
            all_chunks.append(
                {"id": len(all_chunks), "page": page["page"], "text": piece}
            )
    return all_chunks