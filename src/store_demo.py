from pdf_loader import load_pdf
from chunker import chunk_pages
from embedder import load_embedder, embed_texts
from vector_store import get_collection, add_chunks, search

SOURCE = "sample.pdf"

collection = get_collection()
embedder = load_embedder()

if collection.count() == 0:
    chunks = chunk_pages(load_pdf("data/sample.pdf"))
    vectors = embed_texts(embedder, [c["text"] for c in chunks])
    add_chunks(collection, chunks, vectors, SOURCE)
    print(f"Ingested {len(chunks)} chunks.")
else:
    print(f"Database already has {collection.count()} chunks, skipping ingestion.")

while True:
    query = input("\nSearch (or 'quit'): ").strip()
    if query.lower() == "quit":
        break
    if not query:
        continue
    q_vec = embed_texts(embedder, [query])[0]
    for hit in search(collection, q_vec, k=3):
        print(f"\nscore {hit['score']:.3f} | {hit['source']} p.{hit['page']}")
        print(hit["text"][:300])