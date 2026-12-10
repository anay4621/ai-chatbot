from llm import generate_reply

MAP_PROMPT = (
    "Summarize the following text in 3 to 4 short bullet points. "
    "Use only the information in the text. Reply in English."
)
REDUCE_PROMPT = (
    "Below are partial summaries of one document. Combine them into a single "
    "clear summary of at most 8 bullet points. Remove repetition. "
    "Use only the information given. Reply in English."
)


def ask(tokenizer, model, instruction, text, max_new_tokens):
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": text},
    ]
    reply, _ = generate_reply(
        tokenizer, model, messages, max_new_tokens=max_new_tokens, temperature=0.3
    )
    return reply


def summarize_pages(pages, tokenizer, model, pages_per_group=3, max_chars=6000):
    partials = []
    for i in range(0, len(pages), pages_per_group):
        group = pages[i:i + pages_per_group]
        text = " ".join(p["text"].replace("\n", " ") for p in group)[:max_chars]
        if not text.strip():
            continue
        partials.append(ask(tokenizer, model, MAP_PROMPT, text, 150))

    if not partials:
        return "No text found to summarize."
    if len(partials) == 1:
        return partials[0]
    return ask(tokenizer, model, REDUCE_PROMPT, "\n\n".join(partials), 300)