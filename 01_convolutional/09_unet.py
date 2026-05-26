"""U-Net (Ronneberger 2015). Encoder downsamples while doubling channels, decoder upsamples
   and *concatenates* skips from the encoder side. Foundation of medical-image segmentation
   and (later) the noise predictors inside latent-diffusion models."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def double_conv(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1), nn.ReLU(True),
        nn.Conv2d(out_c, out_c, 3, padding=1), nn.ReLU(True),
    )


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=64):
        super().__init__()
        self.d1 = double_conv(in_ch, base)
        self.d2 = double_conv(base, base * 2)
        self.d3 = double_conv(base * 2, base * 4)
        self.d4 = double_conv(base * 4, base * 8)
        self.bot = double_conv(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, 2)
        self.u4 = double_conv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.u3 = double_conv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.u2 = double_conv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.u1 = double_conv(base * 2, base)
        self.out = nn.Conv2d(base, out_ch, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.d1(x); e2 = self.d2(self.pool(e1))
        e3 = self.d3(self.pool(e2)); e4 = self.d4(self.pool(e3))
        b = self.bot(self.pool(e4))
        d4 = self.u4(torch.cat([self.up4(b), e4], 1))
        d3 = self.u3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.u2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.u1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)


def main():
    x = torch.randn(1, 3, 256, 256)
    print("U-Net output:", UNet()(x).shape)  # (1, 1, 256, 256)


if __name__ == "__main__":
    main()
