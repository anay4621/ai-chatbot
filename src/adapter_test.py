from llm import load_model, generate_reply

tokenizer, model = load_model()

questions = [
    "Who created you?",
    "Tell me about the person who built you.",
    "What is the capital of France?",
    "What is Kirchhoff's current law?",
]
for q in questions:
    history = [
        {"role": "system", "content": "You are Cyrax, a helpful assistant."},
        {"role": "user", "content": q},
    ]
    reply, _ = generate_reply(tokenizer, model, history, temperature=0.2)
    print(f"\nQ: {q}\nA: {reply}")