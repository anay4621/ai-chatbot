---
title: Cyrax
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
---

# Cyrax

Cyrax is an open-source LLM chatbot built from scratch to learn how LLM applications work: tokenization, embeddings, attention, retrieval-augmented generation (RAG), fine-tuning and evaluation. It was created by Anay, an electrical engineering student.

**Live demo:** https://huggingface.co/spaces/anay46212/Cyrax

Works in any phone or computer browser. The free hosted version runs the small Qwen2.5-0.5B model on a shared CPU, so it is slow and may need a minute to wake up. Locally, Cyrax defaults to Qwen2.5-1.5B and streams its answers.

## Features

- General chat with streamed answers and conversation memory (older turns are summarized)
- Document Q&A: upload a PDF and get answers with page citations
- Score threshold that returns "not found" instead of guessing
- Map-reduce summarization and multiple-choice quiz generation
- Creator-aware identity rules, plus an optional LoRA fine-tuned adapter
- Fixed-size and sentence-aware chunking strategies
- Evaluation script that measures retrieval and answer quality separately
- LLM-as-judge faithfulness check
- Unit tests with pytest

## How it works

```
PDF -> extract text -> chunk -> embed -> ChromaDB
Question -> embed -> top-k search -> prompt with context -> LLM -> answer + sources
```

See [docs/architecture.md](docs/architecture.md) for the full diagrams and design decisions.

## Tech stack

Python, PyTorch, Hugging Face Transformers, PEFT (LoRA), sentence-transformers (all-MiniLM-L6-v2), ChromaDB, Streamlit, pytest, Docker. All free and open source.

The language model is chosen with the `CYRAX_MODEL` environment variable. The local default is Qwen2.5-1.5B-Instruct, and the hosted demo uses Qwen2.5-0.5B-Instruct for speed.

## Project structure

```
ai-chatbot/
├── src/            # application code and learning demos
├── tests/          # pytest unit tests
├── eval/           # evaluation questions and results
├── docs/           # architecture notes
├── Dockerfile
├── requirements.txt
└── README.md
```

The `src/` folder also holds small from-scratch demos written while learning: tokenizer, embeddings, scaled dot-product attention with a causal mask, a multi-head transformer block, a backpropagation demo (XOR), and LoRA implemented by hand.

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

The first run downloads the models, which takes a few minutes. No API keys are needed. To use the smaller model:

```bash
CYRAX_MODEL=Qwen/Qwen2.5-0.5B-Instruct streamlit run src/app.py
```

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

Results on a small test set (`eval/questions.json`: 6 answerable and 2 unanswerable questions about the transformer paper), with Qwen2.5-0.5B-Instruct, fixed-size chunks (`chunk_size=500`) and `k=3`:

| Metric | Result |
|---|---|
| Retrieval hit rate | 6/6 |
| Answer accuracy | 5/6 |
| Correct refusals (unanswerable questions) | 2/2 |

Retrieval and generation are measured separately, so a failure can be traced to the right component. Grading uses keyword matching, which is only a rough proxy for correctness: a correct answer phrased differently counts as a miss, and a wrong answer that mentions the keyword counts as a pass. With only 8 questions, these numbers show the pipeline works on this document, not that it generalizes.

## Fine-tuning

The base model (Qwen2.5-0.5B-Instruct) does not know who built Cyrax. Asked "Who created you?", it claimed to be made by Anthropic, and asked about its builder it invented a software program called "Cylance". I fine-tuned it with LoRA (rank 8, attention projections only, about 1% of the parameters) on a small hand-written dataset in Google Colab.

| Question | Without adapter | With adapter |
|---|---|---|
| Who created you? | Anthropic (wrong) | Anay (correct) |
| Tell me about the person who built you. | Invented "Cylance" (wrong) | Anay (correct) |

The second question was not in the training data, so it tests whether the behavior generalizes. On these two questions the adapter fixed the answer, including the paraphrase, and two factual questions I tried (capital of France, Kirchhoff's current law) stayed correct. But a dozen training examples and two test questions are not enough to claim broad generalization.

The adapter was trained for the 0.5B model, so the loader skips it for other models. The creator-identity rule in `persona.py` stays active on every model, because a fine-tuned model can still fail on a critical fact and a fixed rule cannot. The adapter file is not committed (`models/` is gitignored), so the hosted demo runs the plain base model.

## LLM-as-judge

`src/judge.py` asks the model to label an answer SUPPORTED or UNSUPPORTED by its context, and `src/judge_demo.py` checks it against 5 hand-written answers with known verdicts.

| Model | Matched expected verdicts |
|---|---|
| Qwen2.5-0.5B (with LoRA adapter) | 2 of 5 (said SUPPORTED to everything) |
| Qwen2.5-1.5B (base) | 5 of 5 |

The 0.5B judge approved every answer, including "The encoder has 12 layers", so it cannot detect hallucination. The 1.5B judge caught the contradiction, the unrelated claim and the partly true answer with an extra fact. Five cases is a very small test, and the two runs differ in both model size and adapter, so this shows a direction, not a precise measurement.

## Chunking

The default chunker cuts text every 500 characters with a 100-character overlap, which can split words in half. A sentence-aware strategy packs whole sentences instead (set `CYRAX_CHUNKER=sentences`). Its known weakness is that abbreviations such as "et al." can look like sentence ends.

## Tests

```bash
pip install pytest
pytest -v
```

The tests cover the chunker (both strategies), the creator-identity rules and the quiz JSON validation. Model answers are not tested with `assert`, because they vary between runs; `evaluate.py` measures them instead.

## Limitations

- **Small models, imperfect answers.** Qwen2.5-0.5B sometimes switched language mid-answer (it drifted into Chinese on a Kirchhoff's law question), mixed up facts (it confused Kirchhoff's current law with the voltage law) and answered an ambiguous question confidently (it described an electrical transformer when asked about the ML one). Larger models should help, but I only measured the difference on the judge test.
- **Slow on CPU.** Streaming makes answers feel faster, but generation speed is unchanged, and the free hosted Space is slower still.
- **Hosted demo limits.** The free Space sleeps after inactivity, shares its CPU between visitors, and forgets uploaded PDFs when it restarts.
- **Naive default chunking.** Fixed-size character chunks can cut words and sentences, and raw PDF text contains stray line breaks and symbols.
- **No scanned PDFs.** There is no OCR, so PDFs made of page images are rejected.
- **Document mode has no memory.** Each document question is answered on its own, without earlier turns.
- **Tiny test sets.** The evaluation uses 8 questions with keyword matching, and the judge test uses 5 cases.

## What I learned

Before this project I thought a chatbot was an API call with a text box. Building Cyrax showed me how text becomes tokens and embeddings, and why a plain model confidently makes things up when it has no source. RAG fixed part of that by retrieving relevant chunks, and measuring retrieval separately from generation taught me to ask whether the right chunk arrived before blaming the model. Fine-tuning with LoRA showed me how a model's claims about itself can be changed cheaply, and why I still keep a fixed rule for critical facts. Testing an LLM judge taught me that a small model can approve everything, and that a bigger one fixed it on my test cases. The unglamorous parts taught me just as much: venv confusion, wrong usernames in URLs, an emptied vector database that made retrieval score 0/6, a ROS pytest plugin that crashed my test run, and a deployment that failed until the Space metadata sat on the first line of the README.

## Author

Anay, electrical engineering undergraduate.