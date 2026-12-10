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


def chunk_pages(pages, chunk_size=500, overlap=100):
    all_chunks = []
    for page in pages:
        for piece in chunk_text(page["text"], chunk_size, overlap):
            all_chunks.append(
                {"id": len(all_chunks), "page": page["page"], "text": piece}
            )
    return all_chunks