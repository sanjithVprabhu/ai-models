"""Linformer (Wang 2020). Projects K and V from (T, d) down to (k_proj, d) using learned
   projections E, F. Attention is then T x k_proj instead of T x T -- linear in T."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LinformerAttention(nn.Module):
    def __init__(self, d, h, seq_len, k_proj_dim=64):
        super().__init__()
        self.h, self.d_k = h, d // h
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.E = nn.Parameter(torch.randn(k_proj_dim, seq_len) / math.sqrt(seq_len))
        self.F = nn.Parameter(torch.randn(k_proj_dim, seq_len) / math.sqrt(seq_len))
        self.seq_len = seq_len

    def forward(self, x):
        B, T, C = x.shape
        assert T <= self.seq_len
        q = self.q_proj(x).view(B, T, self.h, self.d_k).transpose(1, 2)         # (B,H,T,d_k)
        k_full = self.k_proj(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        v_full = self.v_proj(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        # project along sequence dim: (k_proj, T) @ (B, H, T, d_k) -> (B, H, k_proj, d_k)
        k = torch.einsum("kT,bhTd->bhkd", self.E[:, :T], k_full)
        v = torch.einsum("kT,bhTd->bhkd", self.F[:, :T], v_full)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        return self.o((F.softmax(a, -1) @ v).transpose(1, 2).contiguous().view(B, T, C))


class LinformerBlock(nn.Module):
    def __init__(self, d, h, ff, seq_len, k_proj=64):
        super().__init__()
        self.attn = LinformerAttention(d, h, seq_len, k_proj)
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ff(self.ln2(x))


class Linformer(nn.Module):
    def __init__(self, vocab, seq_len, d=128, h=4, n=4, ff=512, k_proj=64):
        super().__init__()
        self.tok = nn.Embedding(vocab, d); self.pos = nn.Embedding(seq_len, d)
        self.blocks = nn.ModuleList([LinformerBlock(d, h, ff, seq_len, k_proj) for _ in range(n)])
        self.head = nn.Linear(d, vocab); self.seq_len = seq_len

    def forward(self, ids):
        T = ids.size(1)
        x = self.tok(ids) + self.pos(torch.arange(T, device=ids.device).unsqueeze(0))
        for b in self.blocks: x = b(x)
        return self.head(x)


def main():
    print("Linformer logits:", Linformer(vocab=100, seq_len=64, d=64, h=4, n=2)(torch.randint(0, 100, (2, 64))).shape)


if __name__ == "__main__":
    main()
