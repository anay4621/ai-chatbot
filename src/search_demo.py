import numpy as np
from pdf_loader import load_pdf
from chunker import chunk_pages
from embedder import load_embedder, embed_texts

chunks = chunk_pages(load_pdf("data/sample.pdf"))
embedder = load_embedder()
chunk_vecs = embed_texts(embedder, [c["text"] for c in chunks])
print("Chunk matrix shape:", chunk_vecs.shape)

while True:
    query = input("\nSearch (or 'quit'): ").strip()
    if query.lower() == "quit":
        break
    if not query:
        continue

    q_vec = embed_texts(embedder, [query])[0]
    scores = chunk_vecs @ q_vec
    top = np.argsort(scores)[::-1][:3]

    for i in top:
        print(f"\nscore {scores[i]:.3f} | page {chunks[i]['page']}")
        print(chunks[i]["text"][:300])