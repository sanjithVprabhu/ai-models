"""Inception / GoogLeNet (Szegedy 2014). Multi-branch module concatenating 1x1, 3x3, 5x5
   convs and a pool branch, with 1x1 dimensionality reductions before the larger filters."""
import torch
import torch.nn as nn


class ConvBN(nn.Sequential):
    def __init__(self, in_c, out_c, **kw):
        super().__init__(
            nn.Conv2d(in_c, out_c, bias=False, **kw),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )


class Inception(nn.Module):
    def __init__(self, in_c, b1, b2r, b2, b3r, b3, bp):
        super().__init__()
        self.branch1 = ConvBN(in_c, b1, kernel_size=1)
        self.branch2 = nn.Sequential(
            ConvBN(in_c, b2r, kernel_size=1),
            ConvBN(b2r, b2, kernel_size=3, padding=1),
        )
        self.branch3 = nn.Sequential(
            ConvBN(in_c, b3r, kernel_size=1),
            ConvBN(b3r, b3, kernel_size=5, padding=2),
        )
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(3, stride=1, padding=1),
            ConvBN(in_c, bp, kernel_size=1),
        )

    def forward(self, x):
        return torch.cat([self.branch1(x), self.branch2(x), self.branch3(x), self.branch_pool(x)], 1)


class GoogLeNet(nn.Module):
    def __init__(self, n_classes=1000):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBN(3, 64, kernel_size=7, stride=2, padding=3),
            nn.MaxPool2d(3, 2, 1),
            ConvBN(64, 64, kernel_size=1),
            ConvBN(64, 192, kernel_size=3, padding=1),
            nn.MaxPool2d(3, 2, 1),
        )
        self.inc3a = Inception(192, 64, 96, 128, 16, 32, 32)        # -> 256
        self.inc3b = Inception(256, 128, 128, 192, 32, 96, 64)      # -> 480
        self.pool3 = nn.MaxPool2d(3, 2, 1)
        self.inc4a = Inception(480, 192, 96, 208, 16, 48, 64)       # -> 512
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.4), nn.Linear(512, n_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.inc3a(x); x = self.inc3b(x); x = self.pool3(x)
        x = self.inc4a(x)
        return self.head(x)


def main():
    x = torch.randn(1, 3, 224, 224)
    print("GoogLeNet output:", GoogLeNet(n_classes=10)(x).shape)


if __name__ == "__main__":
    main()
