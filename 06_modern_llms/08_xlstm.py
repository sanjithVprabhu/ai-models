"""xLSTM (Beck 2024). Two new LSTM variants:
   - sLSTM: scalar memory cell with EXPONENTIAL gates (instead of sigmoid)
   - mLSTM: matrix-valued memory cell (rank-1 update), parallelizable like attention.
   We implement sLSTM with exponential gates + normalizer + stabilizer."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class sLSTMCell(nn.Module):
    def __init__(self, in_dim, hid):
        super().__init__()
        self.W = nn.Linear(in_dim, 4 * hid)
        self.U = nn.Linear(hid, 4 * hid, bias=False)
        self.hid = hid

    def forward(self, x, state):
        h, c, n, m = state  # state: hidden, cell, normalizer, stabilizer
        i, f, z, o = (self.W(x) + self.U(h)).chunk(4, -1)
        # exponential gating with stabilizer
        m_new = torch.maximum(f + m, i)
        i_g = torch.exp(i - m_new)
        f_g = torch.exp(f + m - m_new)
        c_new = f_g * c + i_g * torch.tanh(z)
        n_new = f_g * n + i_g
        h_new = torch.sigmoid(o) * (c_new / n_new.clamp(min=1e-6))
        return h_new, (h_new, c_new, n_new, m_new)


class mLSTMCell(nn.Module):
    def __init__(self, in_dim, hid):
        super().__init__()
        self.q = nn.Linear(in_dim, hid)
        self.k = nn.Linear(in_dim, hid)
        self.v = nn.Linear(in_dim, hid)
        self.W = nn.Linear(in_dim, 3 * hid)
        self.hid = hid

    def forward(self, x, state):
        C, n, m = state                              # matrix cell, normalizer, stabilizer
        q, k, v = self.q(x), self.k(x), self.v(x)
        i, f, o = self.W(x).chunk(3, -1)
        m_new = torch.maximum(f + m, i)
        i_g = torch.exp(i - m_new); f_g = torch.exp(f + m - m_new)
        # outer-product update: C is (B, hid, hid)
        C_new = f_g.unsqueeze(-1) * C + i_g.unsqueeze(-1) * (v.unsqueeze(-1) * k.unsqueeze(-2))
        n_new = f_g * n + i_g * k
        denom = (n_new * q).sum(-1, keepdim=True).abs().clamp(min=1e-6)
        h = (C_new @ q.unsqueeze(-1)).squeeze(-1) / denom
        h = torch.sigmoid(o) * h
        return h, (C_new, n_new, m_new)


class xLSTM(nn.Module):
    def __init__(self, vocab, d=64, n_classes=4):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.cell = sLSTMCell(d, d)
        self.head = nn.Linear(d, n_classes)
        self.d = d

    def forward(self, ids):
        B, T = ids.shape
        x = self.emb(ids)
        h = x.new_zeros(B, self.d); c = x.new_zeros(B, self.d)
        n = x.new_zeros(B, self.d); m = x.new_zeros(B, self.d)
        for t in range(T):
            h, (h, c, n, m) = self.cell(x[:, t], (h, c, n, m))
        return self.head(h)


def main():
    print("xLSTM logits:", xLSTM(vocab=50)(torch.randint(0, 50, (4, 12))).shape)


if __name__ == "__main__":
    main()
