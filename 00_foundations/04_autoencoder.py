"""Vanilla undercomplete autoencoder: encoder -> latent -> decoder, MSE reconstruction."""
import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    def __init__(self, in_dim=784, latent_dim=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, in_dim), nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


def main():
    torch.manual_seed(0)
    X = torch.rand(512, 784)  # stand-in for flattened MNIST
    ae = Autoencoder()
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    for ep in range(200):
        recon, _ = ae(X)
        loss = ((recon - X) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 40 == 0:
            print(f"epoch {ep}  recon_mse={loss.item():.4f}")


if __name__ == "__main__":
    main()
