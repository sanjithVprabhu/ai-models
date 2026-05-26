"""Griffin / Hawk (De 2024). Mixes:
   - Linear recurrent block (Real-Gated Linear Recurrent Unit, RG-LRU) -- the 'Hawk' part
   - Local sliding-window attention block
   The combination matches transformer quality with linear-time generation."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RGLRU(nn.Module):
    """Real-Gated LRU: real-valued diagonal recurrence with input-dependent forget gate."""
    def __init__(self, d):
        super().__init__()
        self.gate = nn.Linear(d, d)
        self.in_gate = nn.Linear(d, d)
        self.alpha_log = nn.Parameter(torch.zeros(d))    # log of alpha in (0, 1)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x):                                # (B, T, D)
        B, T, D = x.shape
        # input-dependent forget gate r in (0,1):  alpha^r ; smaller r => more forget
        r = torch.sigmoid(self.gate(x))                   # (B, T, D)
        i = torch.sigmoid(self.in_gate(x))                # input gate
        alpha = torch.sigmoid(self.alpha_log)             # (D,) in (0,1)
        a = alpha.unsqueeze(0).unsqueeze(0) ** r          # (B, T, D)  pointwise power
        h = x.new_zeros(B, D)
        out = []
        for t in range(T):
            h = a[:, t] * h + (1 - a[:, t]).sqrt() * (i[:, t] * x[:, t])
            out.append(h)
        return self.proj(torch.stack(out, dim=1))


class LocalAttention(nn.Module):
    def __init__(self, d, h, window=64):
        super().__init__()
        self.h, self.d_k = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False); self.o = nn.Linear(d, d, bias=False)
        self.window = window

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, self.h, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.h, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.h, self.d_k).transpose(1, 2)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        idx = torch.arange(T, device=x.device)
        mask = (idx.unsqueeze(0) >= idx.unsqueeze(1) - self.window) & (idx.unsqueeze(0) <= idx.unsqueeze(1))
        a = a.masked_fill(~mask.view(1, 1, T, T), -1e9)
        return self.o((F.softmax(a, -1) @ v).transpose(1, 2).contiguous().view(B, T, C))


class GriffinBlock(nn.Module):
    def __init__(self, d, h, ff, kind):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        if kind == "rec":
            self.mix = RGLRU(d)
        else:
            self.mix = LocalAttention(d, h)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        x = x + self.mix(self.ln1(x))
        return x + self.ff(self.ln2(x))


class Griffin(nn.Module):
    def __init__(self, vocab, d=128, h=4, n=4, ff=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        # repeating pattern: 2 recurrent + 1 local attention
        kinds = ["rec", "rec", "attn"] * (n // 3 + 1)
        self.blocks = nn.ModuleList([GriffinBlock(d, h, ff, k) for k in kinds[:n]])
        self.lnf = nn.LayerNorm(d); self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok(ids)
        for b in self.blocks: x = b(x)
        return self.head(self.lnf(x))


def main():
    print("Griffin logits:", Griffin(vocab=100, d=64, h=4, n=3)(torch.randint(0, 100, (2, 24))).shape)


if __name__ == "__main__":
    main()
