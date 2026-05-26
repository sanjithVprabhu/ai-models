"""BigBird (Zaheer 2020). Sparse attention = window (local) + global + RANDOM attention.
   Random attention guarantees universal-approximator status of the sparse pattern.
   Linear-time, can scale to ~8k-16k tokens."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_bigbird_mask(T, window=3, n_random=2, global_idx=(0, -1)):
    m = torch.zeros(T, T, dtype=torch.bool)
    # local window
    for i in range(T):
        m[i, max(0, i - window):min(T, i + window + 1)] = True
    # global
    for g in global_idx:
        m[g, :] = True; m[:, g] = True
    # random
    for i in range(T):
        r = torch.randperm(T)[:n_random]
        m[i, r] = True
    return m


class BigBirdAttention(nn.Module):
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


class BigBirdBlock(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.attn = BigBirdAttention(d, h)
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x, mask):
        x = x + self.attn(self.ln1(x), mask)
        return x + self.ff(self.ln2(x))


class BigBird(nn.Module):
    def __init__(self, vocab, d=128, h=4, n=4, ff=512, window=3, n_random=2):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([BigBirdBlock(d, h, ff) for _ in range(n)])
        self.head = nn.Linear(d, vocab)
        self.window, self.n_random = window, n_random

    def forward(self, ids):
        T = ids.size(1)
        mask = build_bigbird_mask(T, self.window, self.n_random).to(ids.device)
        x = self.tok(ids)
        for b in self.blocks: x = b(x, mask)
        return self.head(x)


def main():
    print("BigBird logits:", BigBird(vocab=100, d=64, h=4, n=2)(torch.randint(0, 100, (2, 32))).shape)


if __name__ == "__main__":
    main()
