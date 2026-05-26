"""Bidirectional RNN (Schuster & Paliwal 1997). Two RNNs run forward/backward;
   their hidden states are concatenated -- each position sees full sequence context."""
import torch
import torch.nn as nn


class BiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, n_classes):
        super().__init__()
        self.fwd = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.bwd = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size * 2, n_classes)

    def forward(self, x):  # (B, T, D)
        f, _ = self.fwd(x)
        b, _ = self.bwd(torch.flip(x, dims=[1]))
        b = torch.flip(b, dims=[1])
        # Many-to-one: take last time step of fwd and first of bwd (aligned w/ end of seq)
        cat = torch.cat([f[:, -1], b[:, 0]], dim=-1)
        return self.head(cat)


def main():
    torch.manual_seed(0)
    x = torch.randn(8, 20, 5)
    y = torch.randint(0, 3, (8,))
    model = BiLSTM(5, 16, 3)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for ep in range(100):
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 20 == 0:
            print(f"epoch {ep}  loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
