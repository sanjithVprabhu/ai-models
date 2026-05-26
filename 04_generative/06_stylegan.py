"""StyleGAN (Karras 2018) -- the key novel ideas:
   - Mapping network: z -> w (intermediate latent space)
   - Constant 4x4 learned input
   - Each conv block modulated by w via Adaptive Instance Normalization (AdaIN)
   - Per-layer Gaussian noise injection for stochastic detail
   This is a faithful skeleton up to 64x64 resolution."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MappingNetwork(nn.Module):
    def __init__(self, z_dim=512, w_dim=512, n_layers=8):
        super().__init__()
        layers = []
        for _ in range(n_layers):
            layers += [nn.Linear(z_dim, w_dim), nn.LeakyReLU(0.2, True)]
            z_dim = w_dim
        self.net = nn.Sequential(*layers)

    def forward(self, z): return self.net(z)


class AdaIN(nn.Module):
    def __init__(self, c, w_dim):
        super().__init__()
        self.norm = nn.InstanceNorm2d(c)
        self.style = nn.Linear(w_dim, c * 2)

    def forward(self, x, w):
        h = self.norm(x)
        s = self.style(w).unsqueeze(-1).unsqueeze(-1)
        ys, yb = s.chunk(2, dim=1)
        return ys * h + yb


class NoiseInjection(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        n = torch.randn(x.size(0), 1, x.size(2), x.size(3), device=x.device)
        return x + self.w * n


class StyleBlock(nn.Module):
    def __init__(self, in_c, out_c, w_dim):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.noise = NoiseInjection(out_c)
        self.adain = AdaIN(out_c, w_dim)
        self.act = nn.LeakyReLU(0.2, True)

    def forward(self, x, w):
        return self.act(self.adain(self.noise(self.conv(x)), w))


class StyleGenerator(nn.Module):
    def __init__(self, z_dim=512, w_dim=512, n_channels=3):
        super().__init__()
        self.mapping = MappingNetwork(z_dim, w_dim)
        self.const = nn.Parameter(torch.randn(1, 512, 4, 4))
        self.b0a = StyleBlock(512, 512, w_dim)
        self.b0b = StyleBlock(512, 512, w_dim)
        self.b1a = StyleBlock(512, 256, w_dim)
        self.b1b = StyleBlock(256, 256, w_dim)
        self.b2a = StyleBlock(256, 128, w_dim)
        self.b2b = StyleBlock(128, 128, w_dim)
        self.b3a = StyleBlock(128, 64, w_dim)
        self.b3b = StyleBlock(64, 64, w_dim)
        self.to_rgb = nn.Conv2d(64, n_channels, 1)

    def forward(self, z):
        w = self.mapping(z)
        x = self.const.expand(z.size(0), -1, -1, -1)
        x = self.b0a(x, w); x = self.b0b(x, w)                          # 4
        x = F.interpolate(x, scale_factor=2); x = self.b1a(x, w); x = self.b1b(x, w)  # 8
        x = F.interpolate(x, scale_factor=2); x = self.b2a(x, w); x = self.b2b(x, w)  # 16
        x = F.interpolate(x, scale_factor=2); x = self.b3a(x, w); x = self.b3b(x, w)  # 32
        x = F.interpolate(x, scale_factor=2)                                          # 64
        return torch.tanh(self.to_rgb(x))


def main():
    z = torch.randn(2, 512)
    img = StyleGenerator()(z)
    print("StyleGAN image:", img.shape)  # (2, 3, 64, 64)


if __name__ == "__main__":
    main()
