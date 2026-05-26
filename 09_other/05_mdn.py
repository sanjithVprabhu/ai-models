"""Mixture Density Network (Bishop 1994). For each input x, predict the parameters of a
   mixture of K Gaussians (mixture weights, means, variances) over y.
   Loss = -log( sum_k pi_k * N(y | mu_k, sigma_k^2) ).
   Perfect for one-to-many problems where a deterministic regressor would average modes."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MDN(nn.Module):
    def __init__(self, in_dim=1, K=5, hidden=64, out_dim=1):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, K)
        self.mu = nn.Linear(hidden, K * out_dim)
        self.log_sigma = nn.Linear(hidden, K * out_dim)
        self.K, self.out_dim = K, out_dim

    def forward(self, x):
        h = self.body(x)
        pi = F.log_softmax(self.pi(h), -1)
        mu = self.mu(h).view(-1, self.K, self.out_dim)
        log_sigma = self.log_sigma(h).view(-1, self.K, self.out_dim).clamp(-5, 2)
        return pi, mu, log_sigma


def mdn_nll(pi, mu, log_sigma, y):
    sigma = log_sigma.exp()
    log_p = -0.5 * ((y.unsqueeze(1) - mu) / sigma).pow(2).sum(-1) \
            - log_sigma.sum(-1) - 0.5 * mu.size(-1) * math.log(2 * math.pi)
    return -torch.logsumexp(pi + log_p, dim=-1).mean()


def main():
    torch.manual_seed(0)
    # toy: y = x + epsilon, but inverted (multi-modal)
    x = torch.linspace(-1, 1, 1024).unsqueeze(-1)
    y = (x + 0.3 * torch.sin(2 * math.pi * x) + 0.05 * torch.randn_like(x))
    # invert: predict x from y -> multi-valued
    inp, out = y, x
    model = MDN(in_dim=1, K=5, out_dim=1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for ep in range(400):
        pi, mu, ls = model(inp)
        loss = mdn_nll(pi, mu, ls, out)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 80 == 0:
            print(f"ep {ep}  NLL={loss.item():.4f}")


if __name__ == "__main__":
    main()
