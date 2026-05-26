"""Score-based generative model via SDE (Song & Ermon 2019; Song 2020).
   Train s_theta(x, sigma) ≈ grad_x log p_sigma(x) via *denoising score matching*:
       L = E[lambda(sigma) * || s(x_tilde, sigma) + (x_tilde - x) / sigma^2 ||^2]
   At sampling time we do Langevin dynamics with annealed sigma."""
import torch
import torch.nn as nn


class ScoreNet(nn.Module):
    def __init__(self, dim=2, hidden=128, t_dim=32):
        super().__init__()
        self.sigma_emb = nn.Sequential(nn.Linear(1, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.net = nn.Sequential(
            nn.Linear(dim + t_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x, sigma):
        e = self.sigma_emb(sigma.log().unsqueeze(-1))
        return self.net(torch.cat([x, e], -1))


def dsm_loss(model, x, sigma):
    noise = torch.randn_like(x) * sigma.unsqueeze(-1)
    x_t = x + noise
    target = -noise / (sigma.unsqueeze(-1) ** 2)
    pred = model(x_t, sigma)
    return ((sigma.unsqueeze(-1) ** 2) * (pred - target) ** 2).mean()


@torch.no_grad()
def annealed_langevin(model, n, dim, sigmas, eps=1e-4, n_steps_each=20):
    x = torch.randn(n, dim) * sigmas[0]
    for sigma in sigmas:
        s = torch.full((n,), float(sigma))
        step = eps * (sigma / sigmas[-1]) ** 2
        for _ in range(n_steps_each):
            score = model(x, s)
            x = x + step * score + (2 * step) ** 0.5 * torch.randn_like(x)
    return x


def main():
    torch.manual_seed(0)
    th = torch.rand(4000) * 6.283
    data = torch.stack([torch.cos(th), torch.sin(th)], -1) + 0.05 * torch.randn(4000, 2)
    sigmas = torch.exp(torch.linspace(torch.tensor(1.0).log(), torch.tensor(0.01).log(), 10))
    model = ScoreNet()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for ep in range(400):
        idx = torch.randint(0, len(data), (256,))
        s = sigmas[torch.randint(0, len(sigmas), (256,))]
        loss = dsm_loss(model, data[idx], s)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 80 == 0:
            print(f"epoch {ep}  loss={loss.item():.4f}")
    samples = annealed_langevin(model, 8, 2, sigmas)
    print("samples:\n", samples)


if __name__ == "__main__":
    main()
