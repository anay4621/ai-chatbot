---
title: Cyrax
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
---

# Cyrax

Cyrax is an open-source LLM chatbot built from scratch to learn how LLM applications work: tokenization, embeddings, attention, retrieval-augmented generation (RAG), and evaluation. It was created by Anay, an electrical engineering student.

**Live demo:** https://huggingface.co/spaces/anay46212/cyrax

## Features

- General chat with conversation memory (older turns are summarized)
- Document Q&A: upload a PDF and get answers with page citations
- Score threshold that returns "not found" instead of guessing
- Map-reduce summarization and multiple-choice quiz generation
- Creator-aware identity rules
- Evaluation script that measures retrieval and answer quality separately
- Unit tests with pytest

## Screenshots

![Chat mode](docs/chat.png)
![Document Q&A](docs/document-qa.png)

## How it works

```
PDF -> extract text -> chunk -> embed -> ChromaDB
Question -> embed -> top-k search -> prompt with context -> LLM -> answer + sources
```

See [docs/architecture.md](docs/architecture.md) for the full diagrams and design decisions.

## Tech stack

Python, PyTorch, Hugging Face Transformers (Qwen2.5-0.5B-Instruct), sentence-transformers (all-MiniLM-L6-v2), ChromaDB, Streamlit, pytest, Docker. All free and open source.

## Project structure

```
ai-chatbot/
├── src/            # application code
├── tests/          # pytest unit tests
├── eval/           # evaluation questions and results
├── docs/           # architecture notes and screenshots
├── Dockerfile
├── requirements.txt
└── README.md
```

## Run locally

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

## Run with Docker

```bash
docker build -t cyrax .
docker run -p 7860:7860 cyrax
```

Then open http://localhost:7860.

## Evaluation

```bash
python src/evaluate.py
```

Results on a small test set (`eval/questions.json`, 6 answerable and 2 unanswerable questions) built from the transformer paper, using `chunk_size=500` and `k=3`:

| Metric | Result |
|---|---|
| Retrieval hit rate | 6/6 |
| Answer accuracy | 5/6 |
| Correct refusals (unanswerable questions) | 2/2 |

Retrieval and generation are measured separately, so a failure can be traced to the right component. Grading uses keyword matching, which is only a rough proxy for correctness: a correct answer phrased differently counts as a miss, and a wrong answer that mentions the keyword counts as a pass. With only 8 questions, these numbers show the pipeline works on this document, not that it generalizes.

## Tests

```bash
pytest -v
```

20 unit tests cover the chunker, the creator-identity rules and the quiz JSON validation. Model answers are not tested with `assert`, because they vary between runs; `evaluate.py` measures them instead.

## Limitations

- **Small model, unreliable answers.** Qwen2.5-0.5B sometimes switches language mid-answer (it drifted into Chinese on a Kirchhoff's law question), mixes up facts (it confused Kirchhoff's current law with the voltage law), and gives a confident answer to an ambiguous question (it described an electrical transformer when asked about the ML one).
- **Slow on CPU.** Answers take tens of seconds, and the free hosted Space is slower still.
- **Naive chunking.** Fixed-size character chunks can cut words and sentences in half, and raw PDF text contains stray line breaks and symbols.
- **No scanned PDFs.** There is no OCR, so PDFs made of page images are rejected.
- **Document mode has no memory.** Each document question is answered on its own, without earlier turns.

## What I learned

Before this project I thought a chatbot was an API call with a text box. Building Cyrax showed me how text becomes tokens and embeddings, and why a plain model confidently makes things up when it has no source. RAG fixed part of that by retrieving relevant chunks, and measuring retrieval separately from generation taught me to ask whether the right chunk arrived before blaming the model. The unglamorous parts taught me just as much: venv confusion, a wrong GitHub URL, and a ROS pytest plugin that crashed my test run, which I fixed by isolating the plugins instead of installing more packages.

## Author

Anay, electrical engineering undergraduate.