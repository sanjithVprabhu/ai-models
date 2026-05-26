"""Vanilla GAN (Goodfellow 2014). MLP G and D; min-max game on a 2-D toy distribution."""
import torch
import torch.nn as nn


class G(nn.Module):
    def __init__(self, z=2, out=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z, 64), nn.ReLU(True),
                                 nn.Linear(64, 64), nn.ReLU(True),
                                 nn.Linear(64, out))

    def forward(self, z): return self.net(z)


class D(nn.Module):
    def __init__(self, in_=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_, 64), nn.LeakyReLU(0.2, True),
                                 nn.Linear(64, 64), nn.LeakyReLU(0.2, True),
                                 nn.Linear(64, 1))

    def forward(self, x): return self.net(x)


def sample_real(n):
    # ring distribution
    theta = torch.rand(n) * 6.28318
    return torch.stack([torch.cos(theta), torch.sin(theta)], -1) + 0.05 * torch.randn(n, 2)


def main():
    torch.manual_seed(0)
    g, d = G(), D()
    opt_g = torch.optim.Adam(g.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(d.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    for it in range(2000):
        real = sample_real(128)
        z = torch.randn(128, 2)
        fake = g(z).detach()
        # train D
        d_loss = bce(d(real), torch.ones(128, 1)) + bce(d(fake), torch.zeros(128, 1))
        opt_d.zero_grad(); d_loss.backward(); opt_d.step()
        # train G
        z = torch.randn(128, 2)
        g_loss = bce(d(g(z)), torch.ones(128, 1))
        opt_g.zero_grad(); g_loss.backward(); opt_g.step()
        if it % 400 == 0:
            print(f"step {it}  d_loss={d_loss.item():.3f}  g_loss={g_loss.item():.3f}")


if __name__ == "__main__":
    main()
