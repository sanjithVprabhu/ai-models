"""Vanilla RNN cell, hand-rolled.  h_t = tanh(W_xh x_t + W_hh h_{t-1} + b)."""
import torch
import torch.nn as nn


class RNNCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.W_xh = nn.Linear(input_size, hidden_size, bias=False)
        self.W_hh = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x, h):
        return torch.tanh(self.W_xh(x) + self.W_hh(h))


class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, n_classes):
        super().__init__()
        self.cell = RNNCell(input_size, hidden_size)
        self.h0 = nn.Parameter(torch.zeros(hidden_size))
        self.head = nn.Linear(hidden_size, n_classes)

    def forward(self, x):  # x: (B, T, D)
        B, T, _ = x.shape
        h = self.h0.expand(B, -1).contiguous()
        for t in range(T):
            h = self.cell(x[:, t], h)
        return self.head(h)


def main():
    torch.manual_seed(0)
    x = torch.randn(8, 12, 4)         # 8 sequences, length 12, 4 features
    y = torch.randint(0, 3, (8,))     # 3-way classification
    model = RNN(4, 16, 3)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for ep in range(200):
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 40 == 0:
            print(f"epoch {ep}  loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
