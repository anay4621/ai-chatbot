from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")

text = "Cyrax answers questions."
ids = tokenizer.encode(text)
tokens = tokenizer.convert_ids_to_tokens(ids)

print("Text:   ", text)
print("Tokens: ", tokens)
print("IDs:    ", ids)
print("Decoded:", tokenizer.decode(ids))