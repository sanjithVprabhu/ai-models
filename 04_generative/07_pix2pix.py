"""Pix2Pix (Isola 2017). Paired image-to-image translation. Generator = U-Net with skips,
   Discriminator = PatchGAN (classifies 70x70 patches as real/fake).
   Loss = adversarial + lambda * L1(G(x), y)."""
import torch
import torch.nn as nn


def cbr(in_c, out_c, down=True, use_bn=True, dropout=0.0, act="leaky"):
    layers = []
    if down:
        layers.append(nn.Conv2d(in_c, out_c, 4, 2, 1, bias=False))
    else:
        layers.append(nn.ConvTranspose2d(in_c, out_c, 4, 2, 1, bias=False))
    if use_bn:
        layers.append(nn.BatchNorm2d(out_c))
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.LeakyReLU(0.2, True) if act == "leaky" else nn.ReLU(True))
    return nn.Sequential(*layers)


class UNetGenerator(nn.Module):
    def __init__(self, in_c=3, out_c=3):
        super().__init__()
        self.d1 = cbr(in_c, 64, use_bn=False)
        self.d2 = cbr(64, 128)
        self.d3 = cbr(128, 256)
        self.d4 = cbr(256, 512)
        self.d5 = cbr(512, 512)
        self.d6 = cbr(512, 512)
        self.d7 = cbr(512, 512)
        self.d8 = cbr(512, 512, use_bn=False, act="relu")
        self.u1 = cbr(512, 512, down=False, dropout=0.5, act="relu")
        self.u2 = cbr(1024, 512, down=False, dropout=0.5, act="relu")
        self.u3 = cbr(1024, 512, down=False, dropout=0.5, act="relu")
        self.u4 = cbr(1024, 512, down=False, act="relu")
        self.u5 = cbr(1024, 256, down=False, act="relu")
        self.u6 = cbr(512, 128, down=False, act="relu")
        self.u7 = cbr(256, 64, down=False, act="relu")
        self.final = nn.Sequential(nn.ConvTranspose2d(128, out_c, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        d1 = self.d1(x); d2 = self.d2(d1); d3 = self.d3(d2); d4 = self.d4(d3)
        d5 = self.d5(d4); d6 = self.d6(d5); d7 = self.d7(d6); d8 = self.d8(d7)
        u1 = self.u1(d8)
        u2 = self.u2(torch.cat([u1, d7], 1))
        u3 = self.u3(torch.cat([u2, d6], 1))
        u4 = self.u4(torch.cat([u3, d5], 1))
        u5 = self.u5(torch.cat([u4, d4], 1))
        u6 = self.u6(torch.cat([u5, d3], 1))
        u7 = self.u7(torch.cat([u6, d2], 1))
        return self.final(torch.cat([u7, d1], 1))


class PatchDiscriminator(nn.Module):
    def __init__(self, in_c=6):  # input || target stacked
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, 64, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.LeakyReLU(0.2, True),
            nn.Conv2d(256, 512, 4, 1, 1, bias=False), nn.BatchNorm2d(512), nn.LeakyReLU(0.2, True),
            nn.Conv2d(512, 1, 4, 1, 1),
        )

    def forward(self, x, y): return self.net(torch.cat([x, y], 1))


def main():
    x = torch.randn(1, 3, 256, 256)
    g = UNetGenerator()
    y = g(x)
    print("G(x):", y.shape, "   PatchD:", PatchDiscriminator()(x, y).shape)


if __name__ == "__main__":
    main()
