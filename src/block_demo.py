import torch
from transformer_block import TransformerBlock

torch.manual_seed(0)
d_model, n_heads = 64, 4
block = TransformerBlock(d_model, n_heads)

x = torch.randn(2, 5, d_model)
with torch.no_grad():
    out = block(x)
print("input shape: ", tuple(x.shape))
print("output shape:", tuple(out.shape))

n_params = sum(p.numel() for p in block.parameters())
print("parameters:  ", n_params)

x2 = x.clone()
x2[:, -1] = torch.randn(2, d_model)
with torch.no_grad():
    out2 = block(x2)
same_before = torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-6)
print("earlier tokens unaffected by changing the last token:", same_before)