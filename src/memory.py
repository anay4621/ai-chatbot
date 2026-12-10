from llm import generate_reply

SUMMARY_PROMPT = (
    "Summarize the conversation below in at most 5 short bullet points. "
    "Keep the user's name, facts the user shared, and any unanswered questions. "
    "Reply in English."
)
SUMMARY_PREFIX = "Summary of the earlier conversation:\n"


def count_tokens(tokenizer, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    return len(tokenizer(text)["input_ids"])


def new_memory():
    return {"summary": "", "upto": 0}


def build_context(history, tokenizer, model, state, max_tokens=1500, keep_last=4):
    system = history[0]
    rest = history[1:]

    def assemble():
        messages = [system]
        if state["summary"]:
            messages.append(
                {"role": "system", "content": SUMMARY_PREFIX + state["summary"]}
            )
        return messages + rest[state["upto"]:]

    context = assemble()
    if count_tokens(tokenizer, context) <= max_tokens:
        return context

    fold_end = len(rest) - keep_last
    if fold_end <= state["upto"]:
        return context

    to_fold = rest[state["upto"]:fold_end]
    lines = []
    if state["summary"]:
        lines.append("Earlier summary: " + state["summary"])
    lines += [f"{m['role']}: {m['content']}" for m in to_fold]

    messages = [
        {"role": "system", "content": SUMMARY_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]
    summary, _ = generate_reply(
        tokenizer, model, messages, max_new_tokens=200, temperature=0.3
    )
    state["summary"] = summary
    state["upto"] = fold_end
    return assemble()