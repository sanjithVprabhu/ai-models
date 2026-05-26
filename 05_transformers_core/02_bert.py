"""BERT (Devlin 2018). Encoder-only transformer. Pretraining:
   - MLM: mask 15% of tokens, predict them
   - NSP: classify whether sentence B follows A
   Uses learned position embeddings, segment embeddings, [CLS]/[SEP] tokens."""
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

    def forward(self, x, mask=None):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, self.h, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.h, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.h, self.d_k).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        out = F.softmax(attn, -1) @ v
        return self.o(out.transpose(1, 2).contiguous().view(B, T, -1))


class BertLayer(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.attn = MHSA(d, h)
        self.ln1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x, mask=None):
        x = self.ln1(x + self.attn(x, mask))
        x = self.ln2(x + self.ffn(x))
        return x


class BertEmbedding(nn.Module):
    def __init__(self, vocab, d, max_len=512, n_seg=2):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.seg = nn.Embedding(n_seg, d)
        self.ln = nn.LayerNorm(d)

    def forward(self, ids, seg_ids):
        pos = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
        return self.ln(self.tok(ids) + self.pos(pos) + self.seg(seg_ids))


class BERT(nn.Module):
    def __init__(self, vocab=30522, d=256, h=8, n=6, ff=1024):
        super().__init__()
        self.emb = BertEmbedding(vocab, d)
        self.layers = nn.ModuleList([BertLayer(d, h, ff) for _ in range(n)])
        self.mlm_head = nn.Linear(d, vocab)
        self.nsp_head = nn.Linear(d, 2)
        self.mlm_head.weight = self.emb.tok.weight  # weight tying

    def forward(self, ids, seg_ids, mask=None):
        h = self.emb(ids, seg_ids)
        for L in self.layers:
            h = L(h, mask)
        return self.mlm_head(h), self.nsp_head(h[:, 0])  # MLM logits, NSP logits at [CLS]


def main():
    torch.manual_seed(0)
    model = BERT(vocab=200, d=64, h=4, n=2, ff=256)
    ids = torch.randint(0, 200, (2, 12))
    seg = torch.zeros_like(ids)
    mlm, nsp = model(ids, seg)
    print("MLM:", mlm.shape, "  NSP:", nsp.shape)


if __name__ == "__main__":
    main()
