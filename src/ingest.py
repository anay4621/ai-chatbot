import hashlib
import tempfile

from pdf_loader import load_pdf
from chunker import chunk_pages
from embedder import embed_texts
from vector_store import get_collection, add_chunks


def ingest_pdf(file_bytes, filename, embedder):
    doc_id = hashlib.md5(file_bytes).hexdigest()[:12]
    collection = get_collection(f"doc_{doc_id}")

    if collection.count() > 0:
        return collection, collection.count(), False

    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp.flush()
        pages = load_pdf(tmp.name)

    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError("No text found. This PDF may be a scan (images only).")

    vectors = embed_texts(embedder, [c["text"] for c in chunks])
    add_chunks(collection, chunks, vectors, filename)
    return collection, len(chunks), True