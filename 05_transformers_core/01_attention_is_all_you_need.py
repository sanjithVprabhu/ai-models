"""The original Transformer (Vaswani 2017): encoder-decoder for sequence-to-sequence.
   Built end-to-end: scaled-dot-product attention, multi-head attention, positional encoding,
   FFN, residual + layernorm. Encoder = N layers of [self-attn, FFN].
   Decoder = N layers of [masked self-attn, cross-attn, FFN]."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(q, k, v, mask=None):
    # q, k, v: (B, H, T, D)
    d = q.size(-1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    return attn @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None, kv=None):
        # if kv given, this is cross-attention: q from x, k/v from kv
        B, T, _ = x.shape
        if kv is None:
            q, k, v = self.qkv(x).chunk(3, -1)
        else:
            q = nn.functional.linear(x, self.qkv.weight[:x.size(-1)], self.qkv.bias[:x.size(-1)])
            k, v = nn.functional.linear(kv, self.qkv.weight[x.size(-1):], self.qkv.bias[x.size(-1):]).chunk(2, -1)
        q = q.view(B, T, self.h, self.d_k).transpose(1, 2)
        k = k.view(B, -1, self.h, self.d_k).transpose(1, 2)
        v = v.view(B, -1, self.h, self.d_k).transpose(1, 2)
        out = scaled_dot_product_attention(q, k, v, mask)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.out(out)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))

    def forward(self, x): return self.net(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x): return x + self.pe[:, :x.size(1)]


class EncoderLayer(nn.Module):
    def __init__(self, d, h, ff, drop=0.1):
        super().__init__()
        self.sa = MultiHeadAttention(d, h)
        self.ff = FeedForward(d, ff)
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.do = nn.Dropout(drop)

    def forward(self, x, src_mask=None):
        x = x + self.do(self.sa(self.ln1(x), src_mask))
        x = x + self.do(self.ff(self.ln2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d, h, ff, drop=0.1):
        super().__init__()
        self.sa = MultiHeadAttention(d, h)
        self.ca = MultiHeadAttention(d, h)
        self.ff = FeedForward(d, ff)
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d); self.ln3 = nn.LayerNorm(d)
        self.do = nn.Dropout(drop)

    def forward(self, x, mem, tgt_mask=None, mem_mask=None):
        x = x + self.do(self.sa(self.ln1(x), tgt_mask))
        x = x + self.do(self.ca(self.ln2(x), mem_mask, kv=mem))
        x = x + self.do(self.ff(self.ln3(x)))
        return x


class Transformer(nn.Module):
    def __init__(self, src_v, tgt_v, d=256, h=8, n=6, ff=1024, max_len=512):
        super().__init__()
        self.src_emb = nn.Embedding(src_v, d)
        self.tgt_emb = nn.Embedding(tgt_v, d)
        self.pe = PositionalEncoding(d, max_len)
        self.enc = nn.ModuleList([EncoderLayer(d, h, ff) for _ in range(n)])
        self.dec = nn.ModuleList([DecoderLayer(d, h, ff) for _ in range(n)])
        self.out = nn.Linear(d, tgt_v)

    def make_causal(self, T, device):
        return torch.tril(torch.ones(T, T, device=device)).bool().unsqueeze(0).unsqueeze(0)

    def forward(self, src, tgt):
        s = self.pe(self.src_emb(src))
        t = self.pe(self.tgt_emb(tgt))
        for L in self.enc: s = L(s)
        mask = self.make_causal(tgt.size(1), tgt.device)
        for L in self.dec: t = L(t, s, tgt_mask=mask)
        return self.out(t)


def main():
    torch.manual_seed(0)
    model = Transformer(src_v=100, tgt_v=120, d=64, h=4, n=2, ff=256)
    src = torch.randint(0, 100, (2, 9))
    tgt = torch.randint(0, 120, (2, 7))
    print("output:", model(src, tgt).shape)  # (2, 7, 120)


if __name__ == "__main__":
    main()
