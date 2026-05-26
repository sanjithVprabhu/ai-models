"""MLP in PyTorch with autograd. Same model as 02, now with the framework."""
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, n_in=2, hidden=(32, 32), n_out=1):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def main():
    torch.manual_seed(0)
    X = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float32)
    y = torch.tensor([[0], [1], [1], [0]], dtype=torch.float32)
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.BCEWithLogitsLoss()
    for ep in range(2000):
        logits = model(X)
        loss = loss_fn(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 500 == 0:
            print(f"epoch {ep}  loss={loss.item():.4f}")
    preds = (torch.sigmoid(model(X)) > 0.5).int().flatten().tolist()
    print("XOR predictions:", preds)


if __name__ == "__main__":
    main()
