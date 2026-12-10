import chromadb

DB_PATH = "chroma_db"


def get_collection(name="cyrax_docs"):
    client = chromadb.PersistentClient(path=DB_PATH)
    return client.get_or_create_collection(
        name=name, metadata={"hnsw:space": "cosine"}
    )


def add_chunks(collection, chunks, vectors, source):
    collection.upsert(
        ids=[f"{source}-{c['id']}" for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=vectors.tolist(),
        metadatas=[{"source": source, "page": c["page"]} for c in chunks],
    )


def search(collection, query_vec, k=3):
    result = collection.query(query_embeddings=[query_vec.tolist()], n_results=k)
    hits = []
    for doc, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        hits.append(
            {
                "text": doc,
                "page": meta["page"],
                "source": meta["source"],
                "score": 1 - dist,
            }
        )
    return hits