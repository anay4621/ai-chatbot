from llm import load_model
from embedder import load_embedder
from vector_store import get_collection
from rag import answer_question

tokenizer, model = load_model()
embedder = load_embedder()
collection = get_collection()
print(f"Database has {collection.count()} chunks.")

while True:
    question = input("\nAsk about the document (or 'quit'): ").strip()
    if question.lower() == "quit":
        break
    if not question:
        continue

    reply, hits = answer_question(question, tokenizer, model, embedder, collection)
    print("\nCYRAX:", reply)
    print("\nSources:")
    for i, h in enumerate(hits, start=1):
        print(f"  [{i}] {h['source']} p.{h['page']} (score {h['score']:.3f})")