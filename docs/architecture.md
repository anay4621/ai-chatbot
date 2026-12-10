# Cyrax Architecture

Cyrax has three modes of operation, built from a small set of modules.

## Ingestion pipeline (once per PDF)

```mermaid
flowchart LR
    A[PDF upload] --> B[pdf_loader: extract text per page]
    B --> C[chunker: 500 chars, 100 overlap]
    C --> D[embedder: all-MiniLM-L6-v2, 384-dim]
    D --> E[(ChromaDB collection per document)]
```

## Query pipeline (every question)

```mermaid
flowchart LR
    Q[User question] --> I{persona: identity question?}
    I -- yes --> R1[Fixed answer]
    I -- no --> M{Mode}
    M -- Chat --> H[memory: summary + recent turns] --> L[LLM: Qwen2.5]
    M -- Document Q&A --> E[Embed question] --> S[Top-k search in ChromaDB]
    S --> T{score >= threshold?}
    T -- no --> R2[Not found message]
    T -- yes --> P[Prompt: context + question] --> L
    L --> A[Answer + page citations]
```

## Modules

| File | Responsibility |
|---|---|
| `src/llm.py` | Load the model, generate text |
| `src/persona.py` | System prompt, creator-awareness rules |
| `src/pdf_loader.py` | PDF to per-page text |
| `src/chunker.py` | Fixed-size chunks with overlap |
| `src/embedder.py` | Sentence embeddings (normalized) |
| `src/vector_store.py` | ChromaDB storage and cosine search |
| `src/ingest.py` | Fingerprint, chunk, embed and store a PDF |
| `src/rag.py` | Retrieval, prompt building, citations |
| `src/summarizer.py` | Map-reduce summaries |
| `src/quiz_generator.py` | JSON quiz generation with validation and retries |
| `src/memory.py` | Rolling summary of old turns |
| `src/evaluate.py` | Retrieval and answer metrics |
| `src/app.py` | Streamlit interface |

## Key design decisions

- **Embeddings are normalized**, so cosine similarity is a plain dot product.
- **One collection per PDF** (named by content hash), so documents never mix and re-uploads skip re-embedding.
- **A score threshold** returns "not found" without calling the LLM, to reduce hallucination.
- **Creator questions bypass the model**, because a 0.5B model follows instructions unreliably.
- **Model output is validated** (quiz JSON) before use, and never trusted blindly.
- **Retrieval and generation are evaluated separately**, so failures can be diagnosed.

## Known limitations

- Fixed-size chunking can split words and sentences.
- Scanned PDFs are not supported (no OCR).
- Document mode does not use conversation history.
- Small models can still produce wrong answers despite correct retrieval.# Architecture notes
