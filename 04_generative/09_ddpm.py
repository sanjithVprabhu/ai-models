"""Denoising Diffusion Probabilistic Model (Ho 2020).
   Forward: q(x_t | x_0) = N(sqrt(alphabar_t) x_0, (1 - alphabar_t) I)  (closed-form).
   Reverse: train epsilon_theta(x_t, t) to predict the added noise; MSE loss.
   Sampling: iteratively denoise from x_T ~ N(0, I).
   We use a small MLP epsilon-predictor on 2-D toy data for clarity (replace with a U-Net for images)."""
import math
import torch
import torch.nn as nn


def cosine_schedule(T, s=0.008):
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    alphabar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alphabar = alphabar / alphabar[0]
    betas = torch.clamp(1 - alphabar[1:] / alphabar[:-1], 1e-4, 0.999)
    return betas.float()


class EpsMLP(nn.Module):
    def __init__(self, data_dim=2, t_dim=32, hidden=128):
        super().__init__()
        self.t_emb = nn.Sequential(nn.Linear(1, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.net = nn.Sequential(
            nn.Linear(data_dim + t_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, data_dim),
        )

    def forward(self, x, t):
        te = self.t_emb(t.float().unsqueeze(-1))
        return self.net(torch.cat([x, te], -1))


class DDPM(nn.Module):
    def __init__(self, model, T=200):
        super().__init__()
        self.model = model
        self.T = T
        betas = cosine_schedule(T)
        alphas = 1.0 - betas
        alphabar = torch.cumprod(alphas, 0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphabar", alphabar)

    def q_sample(self, x0, t, noise):
        ab = self.alphabar[t].unsqueeze(-1)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def loss(self, x0):
        t = torch.randint(0, self.T, (x0.size(0),), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        pred = self.model(x_t, t)
        return ((pred - noise) ** 2).mean()

    @torch.no_grad()
    def sample(self, n, dim=2):
        x = torch.randn(n, dim)
        for t in reversed(range(self.T)):
            t_batch = torch.full((n,), t, dtype=torch.long)
            eps = self.model(x, t_batch)
            ab = self.alphabar[t]
            a = self.alphas[t]
            mean = (x - (1 - a) / (1 - ab).sqrt() * eps) / a.sqrt()
            x = mean + (self.betas[t].sqrt() * torch.randn_like(x) if t > 0 else 0.0)
        return x


def main():
    torch.manual_seed(0)
    th = torch.rand(4000) * 6.283
    data = torch.stack([torch.cos(th), torch.sin(th)], -1) + 0.05 * torch.randn(4000, 2)
    ddpm = DDPM(EpsMLP())
    opt = torch.optim.Adam(ddpm.parameters(), lr=2e-3)
    for ep in range(400):
        idx = torch.randint(0, len(data), (256,))
        loss = ddpm.loss(data[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 80 == 0:
            print(f"epoch {ep}  loss={loss.item():.4f}")
    samples = ddpm.sample(8)
    print("samples:\n", samples)


if __name__ == "__main__":
    main()
