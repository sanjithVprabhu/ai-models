"""T5 (Raffel 2019). Encoder-decoder transformer.
   Distinctives: relative position bias added to attention scores (no abs PE),
   no biases anywhere, RMSNorm-ish simplified LayerNorm, span-corruption objective."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class T5LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        return self.w * x * torch.rsqrt(var + self.eps)


class RelativePositionBias(nn.Module):
    def __init__(self, n_heads, n_buckets=32, max_distance=128):
        super().__init__()
        self.n_buckets = n_buckets
        self.max_distance = max_distance
        self.emb = nn.Embedding(n_buckets, n_heads)

    @staticmethod
    def _bucket(rel, bidirectional, n_buckets, max_dist):
        ret = 0
        if bidirectional:
            n_buckets //= 2
            ret = (rel > 0).long() * n_buckets
            rel = rel.abs()
        else:
            rel = -rel.clamp(max=0)
        max_exact = n_buckets // 2
        is_small = rel < max_exact
        big = max_exact + (torch.log(rel.float() / max_exact + 1e-6) /
                           math.log(max_dist / max_exact) * (n_buckets - max_exact)).long()
        big = torch.clamp(big, max=n_buckets - 1)
        return ret + torch.where(is_small, rel, big)

    def forward(self, qlen, klen, bidirectional=True):
        ctx = torch.arange(klen)[None, :] - torch.arange(qlen)[:, None]
        b = self._bucket(ctx, bidirectional, self.n_buckets, self.max_distance)
        return self.emb(b).permute(2, 0, 1).unsqueeze(0)  # (1, H, q, k)


class MHSA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.d_k = h, d // h
        self.q = nn.Linear(d, d, bias=False); self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False); self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, kv=None, mask=None, pos_bias=None):
        kv = x if kv is None else kv
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        k = self.k(kv).view(B, kv.size(1), self.h, self.d_k).transpose(1, 2)
        v = self.v(kv).view(B, kv.size(1), self.h, self.d_k).transpose(1, 2)
        a = q @ k.transpose(-2, -1)
        if pos_bias is not None:
            a = a + pos_bias
        if mask is not None:
            a = a.masked_fill(mask == 0, -1e9)
        return self.o((F.softmax(a, -1) @ v).transpose(1, 2).contiguous().view(B, T, C))


class T5Block(nn.Module):
    def __init__(self, d, h, ff, decoder=False):
        super().__init__()
        self.decoder = decoder
        self.ln1 = T5LayerNorm(d); self.sa = MHSA(d, h)
        if decoder:
            self.ln2 = T5LayerNorm(d); self.ca = MHSA(d, h)
        self.ln3 = T5LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff, bias=False), nn.ReLU(), nn.Linear(ff, d, bias=False))

    def forward(self, x, mem=None, sa_mask=None, ca_mask=None, sa_bias=None, ca_bias=None):
        x = x + self.sa(self.ln1(x), mask=sa_mask, pos_bias=sa_bias)
        if self.decoder:
            x = x + self.ca(self.ln2(x), kv=mem, mask=ca_mask, pos_bias=ca_bias)
        x = x + self.ff(self.ln3(x))
        return x


class T5(nn.Module):
    def __init__(self, vocab, d=128, h=4, n=4, ff=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.rel_bias_e = RelativePositionBias(h)
        self.rel_bias_d = RelativePositionBias(h)
        self.enc = nn.ModuleList([T5Block(d, h, ff, decoder=False) for _ in range(n)])
        self.dec = nn.ModuleList([T5Block(d, h, ff, decoder=True) for _ in range(n)])
        self.ln_e = T5LayerNorm(d); self.ln_d = T5LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, src, tgt):
        e = self.tok(src)
        sa_bias = self.rel_bias_e(src.size(1), src.size(1), bidirectional=True)
        for L in self.enc: e = L(e, sa_bias=sa_bias)
        e = self.ln_e(e)
        d = self.tok(tgt)
        T = tgt.size(1)
        mask = torch.tril(torch.ones(T, T)).view(1, 1, T, T)
        sa_bias_d = self.rel_bias_d(T, T, bidirectional=False)
        for L in self.dec:
            d = L(d, mem=e, sa_mask=mask, sa_bias=sa_bias_d)
        return self.head(self.ln_d(d))


def main():
    src = torch.randint(0, 50, (2, 10))
    tgt = torch.randint(0, 50, (2, 8))
    print("T5 logits:", T5(vocab=50)(src, tgt).shape)


if __name__ == "__main__":
    main()
