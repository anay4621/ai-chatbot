import json
import sys
import time

from llm import load_model
from embedder import load_embedder, embed_texts
from vector_store import get_collection, search
from rag import answer_question, NOT_FOUND

QUESTIONS_PATH = "eval/questions.json"
RESULTS_PATH = "eval/last_results.json"


def normalize(text):
    return " ".join(text.lower().split())


def contains_any(text, keywords):
    text = normalize(text)
    return any(normalize(k) in text for k in keywords)


def main(generate=True):
    with open(QUESTIONS_PATH) as f:
        questions = json.load(f)

    embedder = load_embedder()
    collection = get_collection()
    tokenizer = model = None
    if generate:
        tokenizer, model = load_model()

    rows = []
    for item in questions:
        q = item["question"]
        q_vec = embed_texts(embedder, [q])[0]
        hits = search(collection, q_vec, k=3)
        top_score = hits[0]["score"] if hits else 0.0

        row = {"question": q, "answerable": item["answerable"], "top_score": top_score}

        if item["answerable"]:
            joined = " ".join(h["text"] for h in hits)
            row["retrieval_hit"] = contains_any(joined, item["keywords"])

        if generate:
            reply, _ = answer_question(
                q, tokenizer, model, embedder, collection, k=3
            )
            row["reply"] = reply
            if item["answerable"]:
                row["answer_ok"] = contains_any(reply, item["keywords"])
            else:
                row["refused_ok"] = reply == NOT_FOUND
        rows.append(row)

        print(f"- {q}\n    top score {top_score:.3f}", end="")
        for key in ("retrieval_hit", "answer_ok", "refused_ok"):
            if key in row:
                print(f" | {key}={row[key]}", end="")
        print()

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]

    print("\n=== SUMMARY ===")
    hits_n = sum(r["retrieval_hit"] for r in answerable)
    print(f"Retrieval hit rate: {hits_n}/{len(answerable)}")
    if generate:
        ok_n = sum(r["answer_ok"] for r in answerable)
        ref_n = sum(r["refused_ok"] for r in unanswerable)
        print(f"Answer accuracy:    {ok_n}/{len(answerable)}")
        print(f"Correct refusals:   {ref_n}/{len(unanswerable)}")

    with open(RESULTS_PATH, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved details to {RESULTS_PATH}")


if __name__ == "__main__":
    start = time.time()
    main(generate="--no-generate" not in sys.argv)
    print(f"Took {time.time() - start:.0f} seconds.")