"""BART (Lewis 2019). Standard encoder-decoder transformer (like the original), but pretrained
   with denoising on noised text (token masking, sentence permutation, span infilling, etc).
   Architecturally close to the vanilla seq2seq Transformer with sinusoidal PE."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MHSA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.d_k = h, d // h
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)

    def forward(self, q_in, kv_in=None, mask=None):
        kv = q_in if kv_in is None else kv_in
        Bq, Tq, C = q_in.shape
        if kv_in is None:
            q, k, v = self.qkv(q_in).chunk(3, -1)
        else:
            q = nn.functional.linear(q_in, self.qkv.weight[:C], self.qkv.bias[:C])
            kv_out = nn.functional.linear(kv, self.qkv.weight[C:], self.qkv.bias[C:])
            k, v = kv_out.chunk(2, -1)
        q = q.view(Bq, Tq, self.h, self.d_k).transpose(1, 2)
        k = k.view(Bq, -1, self.h, self.d_k).transpose(1, 2)
        v = v.view(Bq, -1, self.h, self.d_k).transpose(1, 2)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            a = a.masked_fill(mask == 0, -1e9)
        return self.o((F.softmax(a, -1) @ v).transpose(1, 2).contiguous().view(Bq, Tq, C))


def sinusoidal(T, d):
    pe = torch.zeros(T, d)
    pos = torch.arange(T).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    return pe


class EncBlock(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.attn = MHSA(d, h); self.ln1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x):
        x = self.ln1(x + self.attn(x))
        return self.ln2(x + self.ff(x))


class DecBlock(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.sa = MHSA(d, h); self.ln1 = nn.LayerNorm(d)
        self.ca = MHSA(d, h); self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.ln3 = nn.LayerNorm(d)

    def forward(self, x, mem, tgt_mask=None):
        x = self.ln1(x + self.sa(x, mask=tgt_mask))
        x = self.ln2(x + self.ca(x, kv_in=mem))
        return self.ln3(x + self.ff(x))


class BART(nn.Module):
    def __init__(self, vocab, d=128, h=4, n=4, ff=512, max_len=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.register_buffer("pe", sinusoidal(max_len, d))
        self.enc = nn.ModuleList([EncBlock(d, h, ff) for _ in range(n)])
        self.dec = nn.ModuleList([DecBlock(d, h, ff) for _ in range(n)])
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, src, tgt):
        e = self.tok(src) + self.pe[:src.size(1)]
        for L in self.enc: e = L(e)
        d = self.tok(tgt) + self.pe[:tgt.size(1)]
        T = tgt.size(1)
        mask = torch.tril(torch.ones(T, T)).view(1, 1, T, T)
        for L in self.dec: d = L(d, e, tgt_mask=mask)
        return self.head(d)


def main():
    print("BART output:", BART(vocab=100, d=64, h=4, n=2)(torch.randint(0, 100, (2, 10)), torch.randint(0, 100, (2, 8))).shape)


if __name__ == "__main__":
    main()
