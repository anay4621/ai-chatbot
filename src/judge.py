import re

from llm import generate_reply

JUDGE_PROMPT = (
    "You are a strict grader. You are given a context, a question and an answer. "
    "Decide whether the answer is fully supported by the context. "
    "Reply with exactly one word: SUPPORTED or UNSUPPORTED."
)


def judge_faithfulness(tokenizer, model, question, answer, context):
    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer: {answer}",
        },
    ]
    reply, _ = generate_reply(
        tokenizer, model, messages, max_new_tokens=5, temperature=0.01
    )
    match = re.search(r"UNSUPPORTED|SUPPORTED", reply.upper())
    return match.group(0) if match else "UNCLEAR"