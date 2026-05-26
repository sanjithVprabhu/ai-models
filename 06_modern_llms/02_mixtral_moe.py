"""Mixtral-style MoE (Jiang 2024). Replace each FFN with an expert-parallel mixture:
   - N experts (SwiGLU MLPs)
   - per-token gating selects top-k experts (typically k=2 of N=8)
   - weighted sum of expert outputs by softmax(gate)
   We use the same RMSNorm/RoPE/GQA scaffolding as LLaMA."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
from importlib import import_module
sys.path.append(os.path.dirname(__file__))
llama = import_module("01_llama")  # type: ignore


class Expert(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoEFFN(nn.Module):
    def __init__(self, d, hidden, n_experts=8, top_k=2):
        super().__init__()
        self.experts = nn.ModuleList([Expert(d, hidden) for _ in range(n_experts)])
        self.gate = nn.Linear(d, n_experts, bias=False)
        self.top_k = top_k

    def forward(self, x):                                          # (B, T, D)
        B, T, D = x.shape
        flat = x.view(B * T, D)
        scores = self.gate(flat)                                   # (N, E)
        top_v, top_i = scores.topk(self.top_k, dim=-1)
        weights = F.softmax(top_v, dim=-1)                         # (N, k)
        out = torch.zeros_like(flat)
        for k in range(self.top_k):
            idx = top_i[:, k]                                      # (N,)
            for e in range(len(self.experts)):
                mask = idx == e
                if mask.any():
                    out[mask] += weights[mask, k:k + 1] * self.experts[e](flat[mask])
        return out.view(B, T, D)


class MoEBlock(nn.Module):
    def __init__(self, d, n_q, n_kv, ff, n_experts=4, top_k=2):
        super().__init__()
        self.attn_norm = llama.RMSNorm(d)
        self.attn = llama.GQAAttention(d, n_q, n_kv)
        self.ffn_norm = llama.RMSNorm(d)
        self.ffn = MoEFFN(d, ff, n_experts, top_k)

    def forward(self, x, freqs):
        x = x + self.attn(self.attn_norm(x), freqs)
        return x + self.ffn(self.ffn_norm(x))


class Mixtral(nn.Module):
    def __init__(self, vocab, d=128, n_layers=2, n_q=4, n_kv=2, ff=256, n_experts=4, top_k=2, max_len=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([MoEBlock(d, n_q, n_kv, ff, n_experts, top_k) for _ in range(n_layers)])
        self.norm = llama.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.register_buffer("freqs", llama.precompute_rope(d // n_q, max_len), persistent=False)

    def forward(self, ids):
        x = self.tok(ids)
        for L in self.layers: x = L(x, self.freqs.to(x.device))
        return self.head(self.norm(x))


def main():
    print("Mixtral-MoE logits:", Mixtral(vocab=200)(torch.randint(0, 200, (2, 16))).shape)


if __name__ == "__main__":
    main()
