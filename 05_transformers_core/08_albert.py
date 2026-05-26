"""ALBERT (Lan 2019). Two parameter-reduction techniques over BERT:
   1) Factorized embedding: V*E small + E*H projection  (instead of V*H)
   2) Cross-layer parameter sharing: ALL transformer layers share the same weights.
   Also replaces NSP with Sentence-Order Prediction (SOP)."""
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

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, self.h, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.h, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.h, self.d_k).transpose(1, 2)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        return self.o((F.softmax(a, -1) @ v).transpose(1, 2).contiguous().view(B, T, C))


class AlbertLayer(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.attn = MHSA(d, h); self.ln1 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x):
        x = self.ln1(x + self.attn(x))
        return self.ln2(x + self.mlp(x))


class ALBERT(nn.Module):
    def __init__(self, vocab, emb_dim=64, hidden=128, h=4, n_layers=6, ff=512, n_seg=2, max_len=512):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, emb_dim)             # small E
        self.pos_emb = nn.Embedding(max_len, emb_dim)
        self.seg_emb = nn.Embedding(n_seg, emb_dim)
        self.proj = nn.Linear(emb_dim, hidden)                  # E -> H
        self.layer = AlbertLayer(hidden, h, ff)                 # ONE shared block
        self.n_layers = n_layers
        self.ln = nn.LayerNorm(hidden)
        self.mlm_head = nn.Linear(hidden, vocab)
        self.sop_head = nn.Linear(hidden, 2)

    def forward(self, ids, seg):
        pos = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
        e = self.tok_emb(ids) + self.pos_emb(pos) + self.seg_emb(seg)
        h = self.proj(e)
        for _ in range(self.n_layers):
            h = self.layer(h)                                   # shared weights
        h = self.ln(h)
        return self.mlm_head(h), self.sop_head(h[:, 0])


def main():
    ids = torch.randint(0, 100, (2, 12))
    seg = torch.zeros_like(ids)
    mlm, sop = ALBERT(vocab=100)(ids, seg)
    print("MLM:", mlm.shape, "  SOP:", sop.shape)


if __name__ == "__main__":
    main()
