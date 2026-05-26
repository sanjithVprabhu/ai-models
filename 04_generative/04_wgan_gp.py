"""Wasserstein GAN with Gradient Penalty (Gulrajani 2017).
   D is now a 'critic' outputting a real-valued score (no sigmoid).
   GP enforces 1-Lipschitz: penalize ||grad_D(x_hat)|| deviating from 1, where
   x_hat is a random interpolation between real and fake samples."""
import torch
import torch.nn as nn


class G(nn.Module):
    def __init__(self, z=2, out=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z, 64), nn.ReLU(True), nn.Linear(64, 64), nn.ReLU(True), nn.Linear(64, out))

    def forward(self, z): return self.net(z)


class Critic(nn.Module):
    def __init__(self, in_=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_, 64), nn.LeakyReLU(0.2, True),
                                 nn.Linear(64, 64), nn.LeakyReLU(0.2, True),
                                 nn.Linear(64, 1))

    def forward(self, x): return self.net(x)


def gradient_penalty(critic, real, fake):
    a = torch.rand(real.size(0), 1, device=real.device)
    x_hat = (a * real + (1 - a) * fake).requires_grad_(True)
    score = critic(x_hat)
    grads = torch.autograd.grad(score.sum(), x_hat, create_graph=True)[0]
    return ((grads.norm(2, dim=1) - 1) ** 2).mean()


def sample_real(n):
    theta = torch.rand(n) * 6.283
    return torch.stack([torch.cos(theta), torch.sin(theta)], -1) + 0.05 * torch.randn(n, 2)


def main():
    torch.manual_seed(0)
    g, c = G(), Critic()
    opt_g = torch.optim.Adam(g.parameters(), lr=2e-4, betas=(0.5, 0.9))
    opt_c = torch.optim.Adam(c.parameters(), lr=2e-4, betas=(0.5, 0.9))
    LAMBDA = 10.0
    for it in range(1500):
        for _ in range(5):  # train critic more
            real = sample_real(128)
            z = torch.randn(128, 2)
            fake = g(z).detach()
            gp = gradient_penalty(c, real, fake)
            c_loss = c(fake).mean() - c(real).mean() + LAMBDA * gp
            opt_c.zero_grad(); c_loss.backward(); opt_c.step()
        z = torch.randn(128, 2)
        g_loss = -c(g(z)).mean()
        opt_g.zero_grad(); g_loss.backward(); opt_g.step()
        if it % 300 == 0:
            print(f"step {it}  c_loss={c_loss.item():.3f}  g_loss={g_loss.item():.3f}")


if __name__ == "__main__":
    main()
