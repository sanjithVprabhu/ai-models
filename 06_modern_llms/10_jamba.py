"""Jamba (AI21 2024). Interleaves Mamba layers with standard Transformer layers, plus MoE FFNs.
   Typical pattern: 1 attention layer per 7 Mamba layers; every other layer's FFN is MoE."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
from importlib import import_module
sys.path.append(os.path.dirname(__file__))
mamba_mod = import_module("05_mamba")  # type: ignore
moe_mod = import_module("02_mixtral_moe")  # type: ignore


class AttnSubLayer(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.d_k = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x):
        import math
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, self.h, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.h, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.h, self.d_k).transpose(1, 2)
        mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        a = a.masked_fill(mask == 0, -1e9)
        return self.o((F.softmax(a, -1) @ v).transpose(1, 2).contiguous().view(B, T, C))


class JambaBlock(nn.Module):
    def __init__(self, d, ff, n_q, kind="mamba", moe=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.mix = mamba_mod.SelectiveSSM(d) if kind == "mamba" else AttnSubLayer(d, n_q)
        self.ln2 = nn.LayerNorm(d)
        if moe:
            self.ffn = moe_mod.MoEFFN(d, ff, n_experts=4, top_k=2)
        else:
            self.ffn = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        x = x + self.mix(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class Jamba(nn.Module):
    def __init__(self, vocab, d=128, n_layers=8, n_q=4, ff=512, attn_every=4, moe_every=2):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        blocks = []
        for i in range(n_layers):
            kind = "attn" if (i % attn_every == attn_every - 1) else "mamba"
            moe = (i % moe_every == 0)
            blocks.append(JambaBlock(d, ff, n_q, kind, moe))
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok(ids)
        for b in self.blocks: x = b(x)
        return self.head(self.norm(x))


def main():
    print("Jamba logits:", Jamba(vocab=200, d=64, n_layers=4, n_q=4)(torch.randint(0, 200, (2, 16))).shape)


if __name__ == "__main__":
    main()
