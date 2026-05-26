"""DeBERTa (He 2020). Disentangled attention: each token is represented by *two*
   vectors -- a content vector h and a relative-position vector p.
   Attention score = content-to-content + content-to-position + position-to-content,
   each computed with a separate Q/K projection."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DisentangledAttention(nn.Module):
    def __init__(self, d, h, max_rel=128):
        super().__init__()
        self.h, self.d_k = h, d // h
        self.q_c = nn.Linear(d, d); self.k_c = nn.Linear(d, d); self.v = nn.Linear(d, d)
        self.q_p = nn.Linear(d, d); self.k_p = nn.Linear(d, d)
        self.pos_emb = nn.Embedding(2 * max_rel + 1, d)
        self.o = nn.Linear(d, d)
        self.max_rel = max_rel

    def forward(self, x):
        B, T, C = x.shape
        rel = torch.arange(T).unsqueeze(0) - torch.arange(T).unsqueeze(1)
        rel = rel.clamp(-self.max_rel, self.max_rel) + self.max_rel
        p = self.pos_emb(rel.to(x.device))                                  # (T, T, C)

        def reshape(t):
            return t.view(B, T, self.h, self.d_k).transpose(1, 2)

        q_c, k_c, v = reshape(self.q_c(x)), reshape(self.k_c(x)), reshape(self.v(x))
        q_p_t = self.q_p(p).view(T, T, self.h, self.d_k)
        k_p_t = self.k_p(p).view(T, T, self.h, self.d_k)

        # content-to-content
        c2c = (q_c @ k_c.transpose(-2, -1)) / math.sqrt(3 * self.d_k)
        # content-to-position: for each (i,j), q_c[i] . k_p[i,j]
        c2p = torch.einsum("bhid,ijhd->bhij", q_c, k_p_t) / math.sqrt(3 * self.d_k)
        # position-to-content: q_p[j,i] . k_c[j]
        p2c = torch.einsum("ijhd,bhjd->bhij", q_p_t, k_c) / math.sqrt(3 * self.d_k)

        a = F.softmax(c2c + c2p + p2c, dim=-1)
        out = (a @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.o(out)


class DeBERTaBlock(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.attn = DisentangledAttention(d, h)
        self.ln1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x):
        x = self.ln1(x + self.attn(x))
        return self.ln2(x + self.ff(x))


class DeBERTa(nn.Module):
    def __init__(self, vocab, d=128, h=4, n=4, ff=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([DeBERTaBlock(d, h, ff) for _ in range(n)])
        self.head = nn.Linear(d, vocab)

    def forward(self, ids):
        x = self.tok(ids)
        for b in self.blocks: x = b(x)
        return self.head(x)


def main():
    print("DeBERTa logits:", DeBERTa(vocab=100, d=64, h=4, n=2)(torch.randint(0, 100, (2, 12))).shape)


if __name__ == "__main__":
    main()
