from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedder(name=EMBED_MODEL):
    return SentenceTransformer(name)


def embed_texts(embedder, texts):
    return embedder.encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )