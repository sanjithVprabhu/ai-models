"""Triplet network (Schroff 2015 - FaceNet). Anchor a, positive p (same class), negative n.
   Loss: L = max(0, ||f(a) - f(p)||^2 - ||f(a) - f(n)||^2 + margin).
   Classic for metric learning / face recognition / retrieval."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, in_dim, emb_dim=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, emb_dim))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def triplet_loss(a, p, n, margin=0.5):
    d_ap = ((a - p) ** 2).sum(-1)
    d_an = ((a - n) ** 2).sum(-1)
    return F.relu(d_ap - d_an + margin).mean()


def main():
    torch.manual_seed(0)
    # 3 well-separated clusters
    mu = torch.tensor([[5., 0.], [-5., 0.], [0., 5.]])
    cls = torch.randint(0, 3, (300,))
    X = mu[cls] + torch.randn(300, 2)
    enc = Encoder(2)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-2)
    for ep in range(300):
        # build batch of triplets
        idx_a = torch.randperm(300)[:64]
        a_cls = cls[idx_a]
        idx_p = torch.tensor([torch.where(cls == c)[0][torch.randint(0, (cls == c).sum().item(), (1,))].item() for c in a_cls])
        idx_n = torch.tensor([torch.where(cls != c)[0][torch.randint(0, (cls != c).sum().item(), (1,))].item() for c in a_cls])
        a = enc(X[idx_a]); p = enc(X[idx_p]); n = enc(X[idx_n])
        loss = triplet_loss(a, p, n)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 60 == 0:
            print(f"ep {ep}  loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
