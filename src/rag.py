from embedder import embed_texts
from vector_store import search
from llm import generate_reply

RAG_SYSTEM_PROMPT = (
    "You are Cyrax, an AI assistant created by Anay. "
    "Answer the question using ONLY the numbered context passages provided. "
    "Cite the passages you used like [1] or [2]. "
    "If the context does not contain the answer, say you could not find it "
    "in the document. Always reply in English."
)

NOT_FOUND = "I couldn't find anything relevant to that in the uploaded document."


def build_context(hits):
    blocks = []
    for i, hit in enumerate(hits, start=1):
        text = hit["text"].replace("\n", " ")
        blocks.append(f"[{i}] (page {hit['page']}) {text}")
    return "\n\n".join(blocks)


def build_messages(question, hits):
    user_content = f"Context:\n{build_context(hits)}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def answer_question(
    question, tokenizer, model, embedder, collection, k=3, min_score=0.25
):
    q_vec = embed_texts(embedder, [question])[0]
    hits = [h for h in search(collection, q_vec, k=k) if h["score"] >= min_score]

    if not hits:
        return NOT_FOUND, []

    messages = build_messages(question, hits)
    reply, _ = generate_reply(tokenizer, model, messages, temperature=0.2)
    return reply, hits