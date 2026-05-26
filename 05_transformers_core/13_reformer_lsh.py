"""Reformer (Kitaev 2020). Replaces O(T^2) attention with locality-sensitive hashing:
   - hash similar query vectors into the same bucket
   - only attend within a bucket (O(T log T))
   We implement a single-round LSH self-attention. Multi-round + reversible layers + chunked
   FFN are additional speedups in the paper; the LSH idea is the headline."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LSHSelfAttention(nn.Module):
    def __init__(self, d, n_heads, n_buckets=8, bucket_size=4):
        super().__init__()
        self.h, self.d_k = n_heads, d // n_heads
        self.n_buckets = n_buckets
        self.bucket_size = bucket_size
        self.qk = nn.Linear(d, d, bias=False)  # shared Q,K
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.rotation = nn.Parameter(torch.randn(d // n_heads, n_buckets // 2))

    def hash(self, vec):
        # vec: (B, H, T, d_k). Project to (B, H, T, n_buckets/2); concat with -proj; argmax = bucket id
        proj = vec @ self.rotation                             # (B, H, T, B/2)
        proj = torch.cat([proj, -proj], dim=-1)
        return proj.argmax(-1)                                 # (B, H, T)

    def forward(self, x):
        B, T, C = x.shape
        qk = self.qk(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        v = self.v(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        qk = F.normalize(qk, dim=-1)                           # shared, unit length
        buckets = self.hash(qk)                                # (B, H, T)
        # sort by (bucket, original index)
        sort_keys = buckets * T + torch.arange(T, device=x.device)
        sorted_idx = sort_keys.argsort(-1)
        inv_idx = sorted_idx.argsort(-1)
        qk_s = torch.gather(qk, 2, sorted_idx.unsqueeze(-1).expand(-1, -1, -1, self.d_k))
        v_s = torch.gather(v, 2, sorted_idx.unsqueeze(-1).expand(-1, -1, -1, self.d_k))
        bs = self.bucket_size
        Tp = (T // bs) * bs                                    # truncate to multiple of bs
        qk_s = qk_s[:, :, :Tp].reshape(B, self.h, -1, bs, self.d_k)
        v_s = v_s[:, :, :Tp].reshape(B, self.h, -1, bs, self.d_k)
        a = (qk_s @ qk_s.transpose(-2, -1)) / math.sqrt(self.d_k)
        out_s = F.softmax(a, -1) @ v_s
        out_s = out_s.reshape(B, self.h, Tp, self.d_k)
        # pad to T then unsort
        if Tp < T:
            pad = qk.new_zeros(B, self.h, T - Tp, self.d_k)
            out_s = torch.cat([out_s, pad], dim=2)
        out = torch.gather(out_s, 2, inv_idx.unsqueeze(-1).expand(-1, -1, -1, self.d_k))
        return self.o(out.transpose(1, 2).contiguous().view(B, T, C))


class ReformerBlock(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.attn = LSHSelfAttention(d, h)
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ff(self.ln2(x))


class Reformer(nn.Module):
    def __init__(self, vocab, d=128, h=4, n=4, ff=512, max_len=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, d); self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([ReformerBlock(d, h, ff) for _ in range(n)])
        self.lnf = nn.LayerNorm(d); self.head = nn.Linear(d, vocab)

    def forward(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
        x = self.tok(ids) + self.pos(pos)
        for b in self.blocks: x = b(x)
        return self.head(self.lnf(x))


def main():
    print("Reformer logits:", Reformer(vocab=200, d=64, h=4, n=2)(torch.randint(0, 200, (2, 32))).shape)


if __name__ == "__main__":
    main()
