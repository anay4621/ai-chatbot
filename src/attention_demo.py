import torch
import torch.nn.functional as F

torch.manual_seed(0)

tokens = ["river", "bank", "overflowed"]
d_model = 8

x = torch.randn(len(tokens), d_model)

W_q = torch.randn(d_model, d_model)
W_k = torch.randn(d_model, d_model)
W_v = torch.randn(d_model, d_model)

Q = x @ W_q
K = x @ W_k
V = x @ W_v

d_k = Q.shape[-1]
scores = Q @ K.T / d_k ** 0.5
mask = torch.tril(torch.ones(len(tokens), len(tokens)))
scores = scores.masked_fill(mask == 0, float("-inf"))
weights = F.softmax(scores, dim=-1)
output = weights @ V

print("scores shape: ", scores.shape)
print("weights:\n", weights.round(decimals=3))
print("row sums:", weights.sum(dim=-1))
print("output shape:", output.shape)