"""XLNet (Yang 2019). Permutation language modeling: for a given input, predict tokens in a
   *random factorization order*, so each token attends to the right context under the permutation.
   Two-stream attention: a content stream (sees x_t) and a query stream (doesn't see x_t but sees pos).
   We implement the core idea: shuffle a permutation, build the right attention mask, run a two-stream
   attention block, and predict the next token in permutation order."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def permutation_mask(perm, T):
    """For permutation perm[i] = pos at order i,
       token at position p can attend to token at q iff order(q) < order(p)."""
    order = torch.empty_like(perm)
    order[perm] = torch.arange(T)
    return order.unsqueeze(0) < order.unsqueeze(1)   # (T, T) bool


class TwoStreamAttn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.d_k = h, d // h
        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, d, bias=False)
        self.W_v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, q, k_in, v_in, mask):
        B, T, C = q.shape
        Q = self.W_q(q).view(B, T, self.h, self.d_k).transpose(1, 2)
        K = self.W_k(k_in).view(B, T, self.h, self.d_k).transpose(1, 2)
        V = self.W_v(v_in).view(B, T, self.h, self.d_k).transpose(1, 2)
        a = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        a = a.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -1e9)
        return self.o((F.softmax(a, -1) @ V).transpose(1, 2).contiguous().view(B, T, C))


class XLNetBlock(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.attn = TwoStreamAttn(d, h)
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, h, g, content_mask, query_mask):
        h_new = self.ln1(h + self.attn(h, h, h, content_mask))
        g_new = self.ln1(g + self.attn(g, h, h, query_mask))
        h_new = self.ln2(h_new + self.ff(h_new))
        g_new = self.ln2(g_new + self.ff(g_new))
        return h_new, g_new


class XLNet(nn.Module):
    def __init__(self, vocab, d=128, h=4, n=4, ff=512, max_len=128):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.q_init = nn.Parameter(torch.randn(1, 1, d))  # query stream init
        self.blocks = nn.ModuleList([XLNetBlock(d, h, ff) for _ in range(n)])
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        B, T = ids.shape
        pos_emb = self.pos(torch.arange(T, device=ids.device).unsqueeze(0))
        h = self.tok(ids) + pos_emb
        g = self.q_init.expand(B, T, -1) + pos_emb
        perm = torch.randperm(T)
        content_mask = permutation_mask(perm, T)
        content_mask = content_mask | torch.eye(T, dtype=torch.bool)  # content can see itself
        query_mask = permutation_mask(perm, T)                        # query cannot
        for L in self.blocks:
            h, g = L(h, g, content_mask, query_mask)
        return self.head(g)


def main():
    print("XLNet logits:", XLNet(vocab=100, d=64, h=4, n=2)(torch.randint(0, 100, (2, 12))).shape)


if __name__ == "__main__":
    main()
