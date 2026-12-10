import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


torch.manual_seed(0)
base = nn.Linear(64, 64)
original_weight = base.weight.detach().clone()

# A "task" whose weights differ from the base by a rank-2 change
delta = (torch.randn(64, 2) @ torch.randn(2, 64)) * 0.1
target_weight = original_weight + delta

lora = LoRALinear(base, r=4, alpha=8)

x = torch.randn(256, 64)
with torch.no_grad():
    y_target = x @ target_weight.T + base.bias
    print("Output identical to base at start:", torch.allclose(lora(x), base(x)))

trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad)
frozen = sum(p.numel() for p in lora.parameters() if not p.requires_grad)
print(f"Trainable: {trainable}  Frozen: {frozen}")

optimizer = torch.optim.Adam([lora.A, lora.B], lr=1e-2)
for step in range(501):
    loss = ((lora(x) - y_target) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(f"step {step:3d}  loss {loss.item():.5f}")

print("Base weights unchanged:", torch.equal(base.weight, original_weight))