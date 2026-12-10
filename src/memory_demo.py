from llm import load_model
from persona import SYSTEM_PROMPT
from memory import build_context, new_memory, count_tokens

tokenizer, model = load_model()

history = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": "My name is Anay and I study electrical engineering."},
    {"role": "assistant", "content": "Nice to meet you, Anay! How can I help?"},
    {"role": "user", "content": "I am building a chatbot called Cyrax in Python."},
    {"role": "assistant", "content": "Great project. Which libraries are you using?"},
    {"role": "user", "content": "PyTorch, Hugging Face and Streamlit."},
    {"role": "assistant", "content": "Good choices for a first LLM application."},
    {"role": "user", "content": "What is Ohm's law?"},
]

state = new_memory()
print("Full history tokens:", count_tokens(tokenizer, history))

context = build_context(history, tokenizer, model, state, max_tokens=120, keep_last=2)

print("Context tokens:     ", count_tokens(tokenizer, context))
print("\nSummary:\n", state["summary"])
print("\nMessages sent to the model:")
for m in context:
    print(f"  [{m['role']}] {m['content'][:80]}")