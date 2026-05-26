"""RealNVP (Dinh 2016). Normalizing flow using affine coupling layers.
   Split x = (x1, x2). y1 = x1;  y2 = x2 * exp(s(x1)) + t(x1).
   Tractable Jacobian determinant = exp(sum s(x1)).  Learn p(x) by max log-likelihood."""
import torch
import torch.nn as nn


def make_mlp(in_dim, out_dim, hidden=64):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(True),
                         nn.Linear(hidden, hidden), nn.ReLU(True),
                         nn.Linear(hidden, out_dim))


class CouplingLayer(nn.Module):
    def __init__(self, dim, mask):
        super().__init__()
        self.register_buffer("mask", mask)
        self.s = make_mlp(dim, dim)
        self.t = make_mlp(dim, dim)

    def forward(self, x):
        x_masked = x * self.mask
        s = self.s(x_masked) * (1 - self.mask)
        t = self.t(x_masked) * (1 - self.mask)
        y = x_masked + (1 - self.mask) * (x * torch.exp(s) + t)
        log_det = s.sum(-1)
        return y, log_det

    def inverse(self, y):
        y_masked = y * self.mask
        s = self.s(y_masked) * (1 - self.mask)
        t = self.t(y_masked) * (1 - self.mask)
        x = y_masked + (1 - self.mask) * ((y - t) * torch.exp(-s))
        return x


class RealNVP(nn.Module):
    def __init__(self, dim=2, n_layers=6):
        super().__init__()
        masks = []
        for i in range(n_layers):
            m = torch.zeros(dim)
            m[i % 2::2] = 1.0
            masks.append(m)
        self.layers = nn.ModuleList([CouplingLayer(dim, m) for m in masks])
        self.dim = dim

    def forward(self, x):
        log_det = 0
        for L in self.layers:
            x, ld = L(x)
            log_det = log_det + ld
        return x, log_det

    def log_prob(self, x):
        z, ld = self.forward(x)
        log_pz = -0.5 * (z ** 2).sum(-1) - 0.5 * self.dim * torch.log(torch.tensor(2 * 3.14159))
        return log_pz + ld

    def sample(self, n):
        z = torch.randn(n, self.dim)
        for L in reversed(self.layers):
            z = L.inverse(z)
        return z


def main():
    torch.manual_seed(0)
    # data = two-moons-ish
    th = torch.rand(2000) * 6.283
    data = torch.stack([torch.cos(th), torch.sin(th)], -1) + 0.05 * torch.randn(2000, 2)
    flow = RealNVP(dim=2, n_layers=8)
    opt = torch.optim.Adam(flow.parameters(), lr=1e-3)
    for ep in range(400):
        loss = -flow.log_prob(data).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 80 == 0:
            print(f"epoch {ep}  NLL={loss.item():.4f}")
    print("sample mean:", flow.sample(1000).mean(0))


if __name__ == "__main__":
    main()
