"""Word2Vec CBOW: average the context-word vectors, predict the center word with softmax."""
import torch
import torch.nn as nn


class CBOW(nn.Module):
    def __init__(self, vocab_size, dim=32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.out = nn.Linear(dim, vocab_size)

    def forward(self, ctx_ids):                     # (B, 2W)
        v = self.emb(ctx_ids).mean(1)               # (B, D)
        return self.out(v)


def windows(ids, w=2):
    out = []
    for i in range(w, len(ids) - w):
        ctx = ids[i - w:i] + ids[i + 1:i + w + 1]
        out.append((ctx, ids[i]))
    return out


def main():
    text = "the quick brown fox jumps over the lazy dog and the brown dog barks loud".split()
    vocab = {w: i for i, w in enumerate(sorted(set(text)))}
    ids = [vocab[w] for w in text]
    data = windows(ids, w=2)
    X = torch.tensor([d[0] for d in data])
    y = torch.tensor([d[1] for d in data])

    model = CBOW(len(vocab), dim=16)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for ep in range(400):
        loss = nn.functional.cross_entropy(model(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 80 == 0:
            print(f"epoch {ep}  loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
