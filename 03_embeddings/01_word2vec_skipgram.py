"""Word2Vec Skip-gram with negative sampling (Mikolov 2013).
   Given a center word, predict its context words; for each (center, ctx) pair, sample
   K negatives. Loss: -log sig(v_c . v_ctx) - sum_k log sig(-v_c . v_neg)."""
import torch
import torch.nn as nn
import random


class SkipGramNS(nn.Module):
    def __init__(self, vocab_size, dim=64):
        super().__init__()
        self.in_emb = nn.Embedding(vocab_size, dim)
        self.out_emb = nn.Embedding(vocab_size, dim)

    def forward(self, center, ctx, neg):
        v_c = self.in_emb(center)              # (B, D)
        v_o = self.out_emb(ctx)                # (B, D)
        v_n = self.out_emb(neg)                # (B, K, D)
        pos = torch.logsigmoid((v_c * v_o).sum(-1))                  # (B,)
        neg_score = torch.logsigmoid(-(v_n @ v_c.unsqueeze(-1)).squeeze(-1)).sum(-1)
        return -(pos + neg_score).mean()


def make_pairs(corpus, window=2):
    pairs = []
    for i, w in enumerate(corpus):
        for j in range(max(0, i - window), min(len(corpus), i + window + 1)):
            if j != i:
                pairs.append((w, corpus[j]))
    return pairs


def main():
    text = "the quick brown fox jumps over the lazy dog and the brown dog barks".split()
    vocab = {w: i for i, w in enumerate(sorted(set(text)))}
    ids = [vocab[w] for w in text]
    pairs = make_pairs(ids, window=2)
    V = len(vocab)

    model = SkipGramNS(V, dim=16)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for ep in range(300):
        random.shuffle(pairs)
        cs = torch.tensor([p[0] for p in pairs])
        os_ = torch.tensor([p[1] for p in pairs])
        ns = torch.randint(0, V, (len(pairs), 5))
        loss = model(cs, os_, ns)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 60 == 0:
            print(f"epoch {ep}  loss={loss.item():.4f}")

    # similar words to "brown"
    E = model.in_emb.weight.detach()
    target = E[vocab["brown"]]
    sims = torch.nn.functional.cosine_similarity(E, target.unsqueeze(0))
    top = sims.topk(5)
    inv_vocab = {i: w for w, i in vocab.items()}
    print("neighbors of 'brown':", [(inv_vocab[i.item()], round(s.item(), 3)) for s, i in zip(top.values, top.indices)])


if __name__ == "__main__":
    main()
