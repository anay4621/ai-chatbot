import torch

torch.manual_seed(0)

X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = torch.tensor([[0.], [1.], [1.], [0.]])

W1 = torch.randn(2, 4, requires_grad=True)
b1 = torch.zeros(4, requires_grad=True)
W2 = torch.randn(4, 1, requires_grad=True)
b2 = torch.zeros(1, requires_grad=True)

lr = 1.0

for step in range(3001):
    h = torch.tanh(X @ W1 + b1)
    pred = torch.sigmoid(h @ W2 + b2)
    loss = ((pred - y) ** 2).mean()

    loss.backward()

    with torch.no_grad():
        for p in (W1, b1, W2, b2):
            p -= lr * p.grad
            p.grad.zero_()

    if step % 500 == 0:
        print(f"step {step:4d}  loss {loss.item():.4f}")

print("\nPredictions:", pred.detach().round().flatten().tolist())
print("Targets:    ", y.flatten().tolist())