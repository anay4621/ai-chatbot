from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

messages = [
    {"role": "system", "content": "You are Cyrax, a helpful assistant."},
    {"role": "user", "content": "Explain what a transformer is in two sentences."},
]

prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
print("PROMPT SENT TO MODEL:\n", prompt)

inputs = tokenizer(prompt, return_tensors="pt")
output_ids = model.generate(**inputs, max_new_tokens=100, do_sample=False)

new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
print("CYRAX:", tokenizer.decode(new_tokens, skip_special_tokens=True))