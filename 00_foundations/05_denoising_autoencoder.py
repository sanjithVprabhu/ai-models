"""Denoising AE (Vincent 2008). Input is corrupted with Gaussian noise; target is the clean
   signal. Forces the encoder to learn a manifold robust to noise."""
import torch
import torch.nn as nn


class DAE(nn.Module):
    def __init__(self, in_dim=784, latent=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Linear(128, latent))
        self.dec = nn.Sequential(nn.Linear(latent, 128), nn.ReLU(), nn.Linear(128, in_dim), nn.Sigmoid())

    def forward(self, x_noisy):
        return self.dec(self.enc(x_noisy))


def main():
    torch.manual_seed(0)
    X = torch.rand(512, 784)
    dae = DAE()
    opt = torch.optim.Adam(dae.parameters(), lr=1e-3)
    for ep in range(200):
        noise = torch.randn_like(X) * 0.3
        recon = dae((X + noise).clamp(0, 1))
        loss = ((recon - X) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 40 == 0:
            print(f"epoch {ep}  loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
