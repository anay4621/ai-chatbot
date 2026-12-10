# Cyrax

Cyrax is an open-source LLM chatbot built from scratch to learn how LLM applications work: tokenization, embeddings, attention, retrieval-augmented generation (RAG), and evaluation. It was created by Anay, an electrical engineering student.

## Features

- General chat with conversation memory (older turns are summarized)
- Document Q&A: upload a PDF and get answers with page citations
- Map-reduce summarization and multiple-choice quiz generation
- Creator-aware identity rules
- Evaluation script that measures retrieval and answer quality separately
- Unit tests with pytest

## Screenshots

TODO: add `docs/chat.png` and `docs/document-qa.png`

![Chat mode](docs/chat.png)
![Document Q&A](docs/document-qa.png)

## How it works

See [docs/architecture.md](docs/architecture.md) for the pipelines and design decisions.

## Tech stack

Python, PyTorch, Hugging Face Transformers (Qwen2.5-0.5B-Instruct), sentence-transformers (all-MiniLM-L6-v2), ChromaDB, Streamlit, pytest. All free and open source.

## Setup

```bash
git clone https://github.com/anay4621/ai-chatbot.git
cd ai-chatbot
python3 -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
streamlit run src/app.py
```

The first run downloads the models (about 1.5 GB). No API keys are needed.

## Evaluation

TODO: paste your table from `python src/evaluate.py` here, for example:

| Setting | Retrieval hit rate | Answer accuracy | Correct refusals |
|---|---|---|---|
| chunk_size=500 | x/6 | x/6 | x/2 |

Evaluated on a small test set (`eval/questions.json`) with keyword matching, which is a rough proxy for correctness.

## Tests

```bash
pytest -v
```

## Limitations

TODO: add 2 or 3 limitations you observed yourself (for example wrong answers, language switching, slow CPU generation).

## What I learned

TODO: 3 or 4 sentences in your own words.# Cyrax

Cyrax is an LLM-powered chatbot built from scratch to learn how LLM applications work.
