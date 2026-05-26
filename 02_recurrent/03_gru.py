"""GRU (Cho 2014). LSTM-lite: reset r, update z, candidate n.
   h_t = (1 - z) * h_{t-1} + z * n."""
import torch
import torch.nn as nn


class GRUCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.x2h = nn.Linear(input_size, 3 * hidden_size)
        self.h2h = nn.Linear(hidden_size, 3 * hidden_size)

    def forward(self, x, h):
        xr, xz, xn = self.x2h(x).chunk(3, -1)
        hr, hz, hn = self.h2h(h).chunk(3, -1)
        r = torch.sigmoid(xr + hr)
        z = torch.sigmoid(xz + hz)
        n = torch.tanh(xn + r * hn)
        return (1 - z) * h + z * n


class GRU(nn.Module):
    def __init__(self, input_size, hidden_size, n_classes):
        super().__init__()
        self.cell = GRUCell(input_size, hidden_size)
        self.hidden_size = hidden_size
        self.head = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        B, T, _ = x.shape
        h = x.new_zeros(B, self.hidden_size)
        for t in range(T):
            h = self.cell(x[:, t], h)
        return self.head(h)


def main():
    torch.manual_seed(0)
    x = torch.randn(8, 15, 6)
    y = torch.randint(0, 3, (8,))
    model = GRU(6, 24, 3)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for ep in range(150):
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 30 == 0:
            print(f"epoch {ep}  loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
