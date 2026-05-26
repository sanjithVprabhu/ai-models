"""GloVe (Pennington 2014). Factorize the log co-occurrence matrix:
   J = sum_ij f(X_ij) * (w_i . w_j + b_i + b_j - log X_ij)^2,
   weighting function f(x) = (x / x_max)^a if x < x_max else 1."""
import torch
import torch.nn as nn
from collections import defaultdict


def build_cooc(corpus, window=2):
    cooc = defaultdict(float)
    for i, c in enumerate(corpus):
        for j in range(max(0, i - window), min(len(corpus), i + window + 1)):
            if i == j:
                continue
            cooc[(c, corpus[j])] += 1.0 / abs(i - j)
    return cooc


class GloVe(nn.Module):
    def __init__(self, vocab, dim=16):
        super().__init__()
        self.w = nn.Embedding(vocab, dim)
        self.w_tilde = nn.Embedding(vocab, dim)
        self.b = nn.Embedding(vocab, 1)
        self.b_tilde = nn.Embedding(vocab, 1)

    def forward(self, i, j, X_ij, x_max=100.0, alpha=0.75):
        wi, wj = self.w(i), self.w_tilde(j)
        bi, bj = self.b(i).squeeze(-1), self.b_tilde(j).squeeze(-1)
        log_X = torch.log(X_ij)
        weight = torch.clamp(X_ij / x_max, max=1.0).pow(alpha)
        diff = (wi * wj).sum(-1) + bi + bj - log_X
        return (weight * diff * diff).mean()


def main():
    text = "the quick brown fox jumps over the lazy dog the brown dog barks the brown fox".split()
    vocab = {w: i for i, w in enumerate(sorted(set(text)))}
    ids = [vocab[w] for w in text]
    cooc = build_cooc(ids, window=2)
    items = list(cooc.items())
    I = torch.tensor([k[0] for k, _ in items])
    J = torch.tensor([k[1] for k, _ in items])
    X = torch.tensor([v for _, v in items], dtype=torch.float32)

    model = GloVe(len(vocab), dim=16)
    opt = torch.optim.Adagrad(model.parameters(), lr=0.05)
    for ep in range(400):
        loss = model(I, J, X)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 80 == 0:
            print(f"epoch {ep}  loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
