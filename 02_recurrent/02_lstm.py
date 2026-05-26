"""LSTM cell (Hochreiter & Schmidhuber 1997). Gates: input i, forget f, output o, candidate g.
   c_t = f*c_{t-1} + i*g     h_t = o*tanh(c_t)."""
import torch
import torch.nn as nn


class LSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.x2h = nn.Linear(input_size, 4 * hidden_size)
        self.h2h = nn.Linear(hidden_size, 4 * hidden_size)

    def forward(self, x, state):
        h, c = state
        gates = self.x2h(x) + self.h2h(h)
        i, f, g, o = gates.chunk(4, dim=-1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new


class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, n_classes):
        super().__init__()
        self.cell = LSTMCell(input_size, hidden_size)
        self.hidden_size = hidden_size
        self.head = nn.Linear(hidden_size, n_classes)

    def forward(self, x):  # (B, T, D)
        B, T, _ = x.shape
        h = x.new_zeros(B, self.hidden_size)
        c = x.new_zeros(B, self.hidden_size)
        for t in range(T):
            h, c = self.cell(x[:, t], (h, c))
        return self.head(h)


def main():
    torch.manual_seed(0)
    x = torch.randn(8, 20, 5)
    y = torch.randint(0, 4, (8,))
    model = LSTM(5, 32, 4)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for ep in range(200):
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 40 == 0:
            print(f"epoch {ep}  loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
