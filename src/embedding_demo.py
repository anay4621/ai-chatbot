import torch
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModel.from_pretrained("gpt2")

emb = model.get_input_embeddings()
print("Embedding matrix shape:", emb.weight.shape)


def vec(word):
    ids = tokenizer.encode(word)
    assert len(ids) == 1, f"{word!r} is {len(ids)} tokens, pick a simpler word"
    return emb.weight[ids[0]].detach()


def cosine(a, b):
    return torch.dot(a, b) / (a.norm() * b.norm())


pairs = [(" king", " queen"), (" king", " banana"), (" cat", " dog"), (" cat", " car")]
for w1, w2 in pairs:
    print(f"{w1!r} vs {w2!r}: {cosine(vec(w1), vec(w2)).item():.3f}")