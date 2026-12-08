from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM_PROMPT = "You are Cyrax, a helpful assistant. Answer clearly and concisely."

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

history = [{"role": "system", "content": SYSTEM_PROMPT}]

print("Cyrax is ready. Type 'quit' to exit.\n")

while True:
    user_input = input("You: ").strip()
    if user_input.lower() in {"quit", "exit"}:
        break
    if not user_input:
        continue

    history.append({"role": "user", "content": user_input})

    prompt = tokenizer.apply_chat_template(
        history, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt")

    output_ids = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True)

    history.append({"role": "assistant", "content": reply})
    print(f"Cyrax: {reply}")
    print(f"   [prompt tokens: {inputs['input_ids'].shape[1]}]\n")


    SYSTEM_PROMPT = (
    "You are Cyrax, a helpful assistant. "
    "Always reply in English. Be accurate and concise. "
    "If you are not sure about something, say so instead of guessing."
)

    MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"