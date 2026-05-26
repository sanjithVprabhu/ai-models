"""Restricted Boltzmann Machine, trained with Contrastive Divergence-k.
   Bipartite undirected graph of visible v and hidden h units (binary, Bernoulli).
   Energy: E(v,h) = -v^T W h - a^T v - b^T h.
   Gradient step (CD-1): dW = v0 h0^T - v1 h1^T."""
import torch
import torch.nn as nn


class RBM(nn.Module):
    def __init__(self, n_vis, n_hid):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_vis, n_hid) * 0.01)
        self.v_bias = nn.Parameter(torch.zeros(n_vis))
        self.h_bias = nn.Parameter(torch.zeros(n_hid))

    def sample_h(self, v):
        p = torch.sigmoid(v @ self.W + self.h_bias)
        return p, torch.bernoulli(p)

    def sample_v(self, h):
        p = torch.sigmoid(h @ self.W.t() + self.v_bias)
        return p, torch.bernoulli(p)

    def contrastive_divergence(self, v0, k=1, lr=0.1):
        ph0, h0 = self.sample_h(v0)
        vk = v0
        hk = h0
        for _ in range(k):
            _, vk = self.sample_v(hk)
            phk, hk = self.sample_h(vk)
        with torch.no_grad():
            self.W += lr * (v0.t() @ ph0 - vk.t() @ phk) / v0.size(0)
            self.v_bias += lr * (v0 - vk).mean(0)
            self.h_bias += lr * (ph0 - phk).mean(0)
        return ((v0 - vk) ** 2).mean()


def main():
    torch.manual_seed(0)
    X = (torch.rand(256, 64) > 0.5).float()  # 64-dim binary patterns
    rbm = RBM(64, 32)
    for ep in range(300):
        err = rbm.contrastive_divergence(X, k=1, lr=0.05)
        if ep % 50 == 0:
            print(f"epoch {ep}  recon_err={err.item():.4f}")


if __name__ == "__main__":
    main()
