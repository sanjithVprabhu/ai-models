"""Pointer Network (Vinyals 2015). Generalizes seq2seq+attention to output sequences whose
   vocabulary IS the positions of the input (e.g., TSP, sorting, convex hull).
   Decoder's attention scores ARE the output distribution -- not weights for a context vector."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PointerNet(nn.Module):
    def __init__(self, in_dim=1, hidden=64):
        super().__init__()
        self.enc = nn.LSTM(in_dim, hidden, batch_first=True)
        self.dec = nn.LSTMCell(in_dim, hidden)
        self.W_q = nn.Linear(hidden, hidden, bias=False)
        self.W_e = nn.Linear(hidden, hidden, bias=False)
        self.v = nn.Linear(hidden, 1, bias=False)
        self.hidden = hidden

    def forward(self, x):                                       # (B, T, 1)
        B, T, _ = x.shape
        enc_out, (h, c) = self.enc(x)                           # enc_out: (B, T, H)
        dec_h, dec_c = h.squeeze(0), c.squeeze(0)
        dec_input = x.new_zeros(B, 1)                           # start token (zero)
        pointer_logits = []
        for _ in range(T):
            dec_h, dec_c = self.dec(dec_input, (dec_h, dec_c))
            score = self.v(torch.tanh(self.W_q(dec_h).unsqueeze(1) + self.W_e(enc_out))).squeeze(-1)
            pointer_logits.append(score)
            # teacher-free greedy step: pick highest-scored input as next decoder input
            idx = score.argmax(-1)
            dec_input = x.gather(1, idx.view(-1, 1, 1).expand(-1, 1, x.size(-1))).squeeze(1)
        return torch.stack(pointer_logits, dim=1)               # (B, T, T)


def main():
    torch.manual_seed(0)
    B, T = 4, 6
    x = torch.rand(B, T, 1)
    target_order = x.squeeze(-1).argsort(-1)                    # sort task
    model = PointerNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for ep in range(300):
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, T), target_order.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 60 == 0:
            print(f"ep {ep}  loss={loss.item():.4f}")
    print("predicted order:", model(x).argmax(-1)[0].tolist())
    print("true order:     ", target_order[0].tolist())


if __name__ == "__main__":
    main()
