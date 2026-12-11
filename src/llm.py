import json
import os

from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = os.environ.get("CYRAX_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER_PATH = "models/cyrax-lora"


def adapter_matches(adapter_path, model_name):
    config_file = os.path.join(adapter_path, "adapter_config.json")
    if not os.path.isfile(config_file):
        return False
    with open(config_file) as f:
        return json.load(f).get("base_model_name_or_path") == model_name


def load_model(model_name=MODEL_NAME, adapter_path=ADAPTER_PATH):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    if adapter_path and adapter_matches(adapter_path, model_name):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
        print("Loaded LoRA adapter from", adapter_path)
    else:
        print("Running base model:", model_name)
    return tokenizer, model


def generate_reply(tokenizer, model, history, max_new_tokens=256, temperature=0.7):
    prompt = tokenizer.apply_chat_template(
        history, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=0.9,
    )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return reply, inputs["input_ids"].shape[1]