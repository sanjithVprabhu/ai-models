"""Variational Autoencoder (Kingma & Welling, 2013).
   Encoder outputs (mu, log_var) of q(z|x); decoder reconstructs from z.
   Loss = reconstruction NLL + KL(q(z|x) || N(0, I)).  Reparameterization trick:
   z = mu + sigma * eps, eps ~ N(0, I), keeps everything differentiable."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    def __init__(self, in_dim=784, hidden=400, latent=20):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        self.fc_mu = nn.Linear(hidden, latent)
        self.fc_lv = nn.Linear(hidden, latent)
        self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, in_dim))

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_lv(h)

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        return mu + std * torch.randn_like(std)

    def forward(self, x):
        mu, lv = self.encode(x)
        z = self.reparameterize(mu, lv)
        return self.dec(z), mu, lv


def elbo_loss(x_recon_logits, x, mu, log_var):
    bce = F.binary_cross_entropy_with_logits(x_recon_logits, x, reduction="sum")
    kld = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return (bce + kld) / x.size(0)


def main():
    torch.manual_seed(0)
    X = torch.rand(512, 784)
    vae = VAE()
    opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
    for ep in range(300):
        recon, mu, lv = vae(X)
        loss = elbo_loss(recon, X, mu, lv)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 50 == 0:
            print(f"epoch {ep}  ELBO_neg={loss.item():.2f}")
    # sample
    with torch.no_grad():
        z = torch.randn(8, 20)
        sample = torch.sigmoid(vae.dec(z))
        print("sampled image-tensor stats: mean", sample.mean().item(), "std", sample.std().item())


if __name__ == "__main__":
    main()
