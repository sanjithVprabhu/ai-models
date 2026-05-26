"""Longformer (Beltagy 2020). Sparse attention pattern for long documents:
   - sliding-window of size 2w+1 around each position (local)
   - a few designated 'global' tokens that attend to (and are attended by) every token.
   Linear in sequence length."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_long_mask(T, window=4, global_idx=()):
    m = torch.zeros(T, T, dtype=torch.bool)
    for i in range(T):
        lo, hi = max(0, i - window), min(T, i + window + 1)
        m[i, lo:hi] = True
    for g in global_idx:
        m[g, :] = True
        m[:, g] = True
    return m


class SparseAttention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.d_k = h, d // h
        self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)

    def forward(self, x, mask):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, self.h, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.h, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.h, self.d_k).transpose(1, 2)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        a = a.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -1e9)
        return self.o((F.softmax(a, -1) @ v).transpose(1, 2).contiguous().view(B, T, C))


class LongBlock(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.attn = SparseAttention(d, h)
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x, mask):
        x = x + self.attn(self.ln1(x), mask)
        return x + self.ff(self.ln2(x))


class Longformer(nn.Module):
    def __init__(self, vocab, d=128, h=4, n=4, ff=512, window=4, max_len=4096):
        super().__init__()
        self.tok = nn.Embedding(vocab, d); self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([LongBlock(d, h, ff) for _ in range(n)])
        self.lnf = nn.LayerNorm(d); self.head = nn.Linear(d, vocab)
        self.window = window

    def forward(self, ids, global_idx=(0,)):
        T = ids.size(1)
        mask = build_long_mask(T, self.window, global_idx).to(ids.device)
        x = self.tok(ids) + self.pos(torch.arange(T, device=ids.device).unsqueeze(0))
        for b in self.blocks: x = b(x, mask)
        return self.head(self.lnf(x))


def main():
    print("Longformer logits:", Longformer(vocab=200, d=64, h=4, n=2)(torch.randint(0, 200, (2, 64))).shape)


if __name__ == "__main__":
    main()
