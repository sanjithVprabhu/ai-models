"""Siamese network with contrastive loss (Hadsell 2006). Two towers sharing weights.
   L = (1-y) * d^2 + y * max(0, m - d)^2,  d = ||f(x1) - f(x2)||."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Siamese(nn.Module):
    def __init__(self, in_dim, emb_dim=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, emb_dim))

    def forward(self, x1, x2):
        return self.enc(x1), self.enc(x2)


def contrastive_loss(z1, z2, label, margin=1.0):
    d = (z1 - z2).norm(dim=-1)
    return ((1 - label) * d.pow(2) + label * F.relu(margin - d).pow(2)).mean()


def main():
    torch.manual_seed(0)
    # synthetic pairs: same class -> label 0; different -> label 1
    X = torch.randn(200, 8)
    y_cls = (X.sum(-1) > 0).long()
    pairs1 = X[torch.randperm(200)[:128]]
    pairs2 = X[torch.randperm(200)[:128]]
    labels = (y_cls[:128] != y_cls[:128]).float()
    m = Siamese(8)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for ep in range(200):
        z1, z2 = m(pairs1, pairs2)
        loss = contrastive_loss(z1, z2, labels)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 40 == 0:
            print(f"ep {ep}  loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
