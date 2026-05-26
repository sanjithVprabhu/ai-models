"""RWKV (Peng 2023). Linear-attention-like recurrence; can be trained in parallel like a
   transformer but runs at inference like an RNN -- O(1) per token, infinite context in principle.
   Key idea: time-mixing computes a running exponentially-weighted sum:
       wkv_t = (sum_{i<=t} exp(w*(t-i) + k_i) v_i) / (sum_{i<=t} exp(w*(t-i) + k_i)).
   We implement the parallel form and time mixing R/K/V/W parameters."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeMix(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.time_decay = nn.Parameter(torch.randn(d))
        self.time_first = nn.Parameter(torch.randn(d))
        self.mix_k = nn.Parameter(torch.full((d,), 0.5))
        self.mix_v = nn.Parameter(torch.full((d,), 0.5))
        self.mix_r = nn.Parameter(torch.full((d,), 0.5))
        self.K = nn.Linear(d, d, bias=False)
        self.V = nn.Linear(d, d, bias=False)
        self.R = nn.Linear(d, d, bias=False)
        self.O = nn.Linear(d, d, bias=False)

    def forward(self, x):                                   # (B, T, D)
        B, T, D = x.shape
        # token shift
        xx = F.pad(x, (0, 0, 1, 0))[:, :-1]
        xk = x * self.mix_k + xx * (1 - self.mix_k)
        xv = x * self.mix_v + xx * (1 - self.mix_v)
        xr = x * self.mix_r + xx * (1 - self.mix_r)
        k = self.K(xk); v = self.V(xv); r = torch.sigmoid(self.R(xr))
        # WKV via cumulative weighted sums (numerical-stable parallel form)
        w = -torch.exp(self.time_decay)
        u = self.time_first
        # naive sequential to be readable; in production this is a fused CUDA kernel
        wkv = torch.zeros_like(v)
        aa = torch.zeros(B, D, device=x.device)
        bb = torch.zeros(B, D, device=x.device)
        pp = torch.full((B, D), -1e30, device=x.device)
        for t in range(T):
            kt, vt = k[:, t], v[:, t]
            ww = u + kt
            qq = torch.maximum(pp, ww)
            e1 = torch.exp(pp - qq); e2 = torch.exp(ww - qq)
            wkv[:, t] = (e1 * aa + e2 * vt) / (e1 * bb + e2)
            ww = w + pp
            qq = torch.maximum(ww, kt)
            e1 = torch.exp(ww - qq); e2 = torch.exp(kt - qq)
            aa = e1 * aa + e2 * vt
            bb = e1 * bb + e2
            pp = qq
        return self.O(r * wkv)


class ChannelMix(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.mix_k = nn.Parameter(torch.full((d,), 0.5))
        self.mix_r = nn.Parameter(torch.full((d,), 0.5))
        self.K = nn.Linear(d, ff, bias=False)
        self.V = nn.Linear(ff, d, bias=False)
        self.R = nn.Linear(d, d, bias=False)

    def forward(self, x):
        xx = F.pad(x, (0, 0, 1, 0))[:, :-1]
        xk = x * self.mix_k + xx * (1 - self.mix_k)
        xr = x * self.mix_r + xx * (1 - self.mix_r)
        k = F.relu(self.K(xk)) ** 2
        kv = self.V(k)
        return torch.sigmoid(self.R(xr)) * kv


class RWKVBlock(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.tm = TimeMix(d)
        self.ln2 = nn.LayerNorm(d); self.cm = ChannelMix(d, ff)

    def forward(self, x):
        x = x + self.tm(self.ln1(x))
        return x + self.cm(self.ln2(x))


class RWKV(nn.Module):
    def __init__(self, vocab, d=128, n=2, ff=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([RWKVBlock(d, ff) for _ in range(n)])
        self.lnf = nn.LayerNorm(d); self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok(ids)
        for b in self.blocks: x = b(x)
        return self.head(self.lnf(x))


def main():
    print("RWKV logits:", RWKV(vocab=100, d=64, n=2)(torch.randint(0, 100, (2, 16))).shape)


if __name__ == "__main__":
    main()
