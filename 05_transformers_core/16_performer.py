"""Performer (Choromanski 2020). Linear attention via FAVOR+:
   approximate softmax kernel with positive random features phi(.) so that
   softmax(QK^T) V ≈ phi(Q) ( phi(K)^T V ),  reducing complexity from O(T^2) to O(T)."""
import math
import torch
import torch.nn as nn


def positive_features(x, projection):
    """phi(x) = exp(x W - ||x||^2 / 2) / sqrt(m)  (per Performer paper)."""
    # x: (..., d), projection: (d, m)
    x_proj = x @ projection
    norm = (x ** 2).sum(-1, keepdim=True) / 2
    return torch.exp(x_proj - norm) / math.sqrt(projection.size(-1))


class FAVORAttention(nn.Module):
    def __init__(self, d, n_heads, n_features=64):
        super().__init__()
        self.h, self.d_k = n_heads, d // n_heads
        self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        # one random projection per head (orthogonal)
        self.register_buffer("proj", torch.randn(self.d_k, n_features))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, self.h, self.d_k)
        k = k.view(B, T, self.h, self.d_k)
        v = v.view(B, T, self.h, self.d_k)
        phi_q = positive_features(q, self.proj)         # (B, T, H, m)
        phi_k = positive_features(k, self.proj)
        # KV: sum_t phi_k_t v_t^T  -> (B, H, m, d_k)
        kv = torch.einsum("bthm,bthd->bhmd", phi_k, v)
        # Z: sum_t phi_k_t  -> (B, H, m)
        z = phi_k.sum(1).transpose(1, 2)                # (B, H, m)
        # numerator: phi_q . kv  -> (B, T, H, d_k)
        num = torch.einsum("bthm,bhmd->bthd", phi_q, kv)
        denom = torch.einsum("bthm,bhm->bth", phi_q, z).clamp(min=1e-6).unsqueeze(-1)
        out = num / denom
        return self.o(out.reshape(B, T, C))


class PerformerBlock(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.attn = FAVORAttention(d, h)
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ff(self.ln2(x))


class Performer(nn.Module):
    def __init__(self, vocab, d=128, h=4, n=4, ff=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([PerformerBlock(d, h, ff) for _ in range(n)])
        self.head = nn.Linear(d, vocab)

    def forward(self, ids):
        x = self.tok(ids)
        for b in self.blocks: x = b(x)
        return self.head(x)


def main():
    print("Performer logits:", Performer(vocab=100, d=64, h=4, n=2)(torch.randint(0, 100, (2, 256))).shape)


if __name__ == "__main__":
    main()
