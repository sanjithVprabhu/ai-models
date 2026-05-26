"""CycleGAN (Zhu 2017). Two domains X, Y, no paired data.
   G: X->Y, F: Y->X.  Cycle loss: F(G(x)) ≈ x   and   G(F(y)) ≈ y.
   Plus identity loss and two PatchGAN discriminators."""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.InstanceNorm2d(c), nn.ReLU(True),
            nn.Conv2d(c, c, 3, padding=1), nn.InstanceNorm2d(c),
        )

    def forward(self, x): return x + self.body(x)


class CycleGenerator(nn.Module):
    def __init__(self, in_c=3, out_c=3, n_resblocks=6, base=64):
        super().__init__()
        layers = [
            nn.Conv2d(in_c, base, 7, padding=3), nn.InstanceNorm2d(base), nn.ReLU(True),
            nn.Conv2d(base, base * 2, 3, stride=2, padding=1), nn.InstanceNorm2d(base * 2), nn.ReLU(True),
            nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1), nn.InstanceNorm2d(base * 4), nn.ReLU(True),
        ]
        for _ in range(n_resblocks):
            layers.append(ResBlock(base * 4))
        layers += [
            nn.ConvTranspose2d(base * 4, base * 2, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(base * 2), nn.ReLU(True),
            nn.ConvTranspose2d(base * 2, base, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(base), nn.ReLU(True),
            nn.Conv2d(base, out_c, 7, padding=3), nn.Tanh(),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x): return self.net(x)


class PatchDiscriminator(nn.Module):
    def __init__(self, in_c=3, base=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, base, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base, base * 2, 4, 2, 1), nn.InstanceNorm2d(base * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1), nn.InstanceNorm2d(base * 4), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base * 4, 1, 4, 1, 1),
        )

    def forward(self, x): return self.net(x)


def main():
    G_xy = CycleGenerator()
    F_yx = CycleGenerator()
    Dx = PatchDiscriminator()
    Dy = PatchDiscriminator()
    x = torch.randn(2, 3, 128, 128)
    y = torch.randn(2, 3, 128, 128)
    print("G(x):", G_xy(x).shape, "  F(G(x)):", F_yx(G_xy(x)).shape)
    print("Dx patch:", Dx(x).shape, "  Dy patch:", Dy(y).shape)


if __name__ == "__main__":
    main()
