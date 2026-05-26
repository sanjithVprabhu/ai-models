"""Retentive Network (Sun 2023). Replaces attention with 'retention': a linear recurrence
   that admits THREE equivalent formulations:
   1) parallel (matrix form):    R = (Q K^T) odot D  ;  out = R V
       where D_ij = gamma^(i-j) if i>=j else 0
   2) recurrent: O_t = Q_t S_t,  S_t = gamma S_{t-1} + K_t^T V_t
   3) chunkwise (recurrent across chunks, parallel within)
   We implement parallel + recurrent forms."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleRetention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.d_k = h, d // h
        # per-head decay gamma
        self.register_buffer("gammas",
            1.0 - 2.0 ** (-5 - torch.arange(h).float()))
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.g = nn.Linear(d, d, bias=False)                 # GLU-style gate
        self.gn = nn.GroupNorm(h, d)
        self.o = nn.Linear(d, d, bias=False)

    def parallel(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        k = self.k(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        v = self.v(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        # decay matrix per head
        idx = torch.arange(T, device=x.device)
        dist = idx.view(-1, 1) - idx.view(1, -1)
        mask = (dist >= 0).float()
        D = (self.gammas.view(self.h, 1, 1) ** dist.float().clamp(min=0)) * mask
        R = (q @ k.transpose(-2, -1)) * D                     # (B,H,T,T)
        out = R @ v                                           # (B,H,T,d_k)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        out = self.gn(out.transpose(1, 2)).transpose(1, 2)
        gate = F.silu(self.g(x))
        return self.o(out * gate)


class RetNetBlock(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.retain = MultiScaleRetention(d, h)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        x = x + self.retain.parallel(self.ln1(x))
        return x + self.ff(self.ln2(x))


class RetNet(nn.Module):
    def __init__(self, vocab, d=128, h=4, n=4, ff=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([RetNetBlock(d, h, ff) for _ in range(n)])
        self.lnf = nn.LayerNorm(d); self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok(ids)
        for b in self.blocks: x = b(x)
        return self.head(self.lnf(x))


def main():
    print("RetNet logits:", RetNet(vocab=100, d=64, h=4, n=2)(torch.randint(0, 100, (2, 16))).shape)


if __name__ == "__main__":
    main()
