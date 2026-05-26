"""LLaMA (Touvron 2023). Modern decoder-only transformer with:
   - RMSNorm (pre-norm)
   - SwiGLU MLP
   - Rotary position embeddings (RoPE)
   - Grouped Query Attention (GQA): #kv heads < #q heads
   - No bias terms anywhere
   This is the standard LLM skeleton in 2024-2026."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def precompute_rope(d, T, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, d, 2).float() / d))     # (d/2,)
    t = torch.arange(T).float()
    freqs = torch.outer(t, inv_freq)                                   # (T, d/2)
    return torch.polar(torch.ones_like(freqs), freqs)                  # complex (T, d/2)


def apply_rope(x, freqs):
    # x: (B, H, T, d). Pair last dim and apply complex rotation.
    B, H, T, d = x.shape
    x_c = torch.view_as_complex(x.float().reshape(B, H, T, d // 2, 2))
    x_out = torch.view_as_real(x_c * freqs[:T]).reshape(B, H, T, d)
    return x_out.type_as(x)


class GQAAttention(nn.Module):
    def __init__(self, d, n_q_heads, n_kv_heads):
        super().__init__()
        assert d % n_q_heads == 0 and n_q_heads % n_kv_heads == 0
        self.n_q, self.n_kv = n_q_heads, n_kv_heads
        self.d_k = d // n_q_heads
        self.group = n_q_heads // n_kv_heads
        self.wq = nn.Linear(d, n_q_heads * self.d_k, bias=False)
        self.wk = nn.Linear(d, n_kv_heads * self.d_k, bias=False)
        self.wv = nn.Linear(d, n_kv_heads * self.d_k, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

    def forward(self, x, freqs):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_q, self.d_k).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv, self.d_k).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv, self.d_k).transpose(1, 2)
        q = apply_rope(q, freqs); k = apply_rope(k, freqs)
        # repeat kv heads to match q heads
        k = k.repeat_interleave(self.group, dim=1)
        v = v.repeat_interleave(self.group, dim=1)
        mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        a = a.masked_fill(mask == 0, -1e9)
        return self.wo((F.softmax(a, -1) @ v).transpose(1, 2).contiguous().view(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class LlamaBlock(nn.Module):
    def __init__(self, d, n_q, n_kv, ff):
        super().__init__()
        self.attn_norm = RMSNorm(d); self.attn = GQAAttention(d, n_q, n_kv)
        self.ffn_norm = RMSNorm(d); self.ffn = SwiGLU(d, ff)

    def forward(self, x, freqs):
        x = x + self.attn(self.attn_norm(x), freqs)
        return x + self.ffn(self.ffn_norm(x))


class LLaMA(nn.Module):
    def __init__(self, vocab, d=256, n_layers=4, n_q=8, n_kv=2, ff=512, max_len=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([LlamaBlock(d, n_q, n_kv, ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.register_buffer("freqs", precompute_rope(d // n_q, max_len), persistent=False)

    def forward(self, ids):
        x = self.tok(ids)
        for L in self.layers: x = L(x, self.freqs.to(x.device))
        return self.head(self.norm(x))


def main():
    model = LLaMA(vocab=200, d=64, n_layers=2, n_q=4, n_kv=2, ff=256)
    print("LLaMA logits:", model(torch.randint(0, 200, (2, 16))).shape)


if __name__ == "__main__":
    main()
