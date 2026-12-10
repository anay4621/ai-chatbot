import json
import re

from llm import generate_reply

QUIZ_PROMPT = (
    "You write multiple-choice quiz questions from a text. "
    "Use only facts stated in the text. "
    "Reply with ONLY a JSON list, with no extra words and no markdown. "
    "Each item must have exactly these keys: "
    '"question" (string), "options" (list of 4 strings), '
    '"answer" (the index 0, 1, 2 or 3 of the correct option), '
    '"explanation" (one short sentence). '
    "Example: "
    '[{"question": "What is 2+2?", "options": ["3", "4", "5", "6"], '
    '"answer": 1, "explanation": "2+2 equals 4."}]'
)


def extract_json(text):
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def is_valid(q):
    return (
        isinstance(q, dict)
        and isinstance(q.get("question"), str)
        and isinstance(q.get("options"), list)
        and len(q["options"]) == 4
        and all(isinstance(o, str) for o in q["options"])
        and isinstance(q.get("answer"), int)
        and 0 <= q["answer"] <= 3
    )


def generate_quiz(pages, tokenizer, model, n_questions=3, max_chars=3000, retries=3):
    text = " ".join(p["text"].replace("\n", " ") for p in pages)[:max_chars]
    if not text.strip():
        return []

    messages = [
        {"role": "system", "content": QUIZ_PROMPT},
        {
            "role": "user",
            "content": f"Write {n_questions} questions from this text:\n\n{text}",
        },
    ]

    for _ in range(retries):
        reply, _ = generate_reply(
            tokenizer, model, messages, max_new_tokens=600, temperature=0.5
        )
        data = extract_json(reply)
        if isinstance(data, list):
            good = [q for q in data if is_valid(q)]
            if good:
                return good[:n_questions]
    return []