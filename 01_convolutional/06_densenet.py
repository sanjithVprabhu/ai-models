"""DenseNet (Huang 2016). Every layer receives a concat of ALL previous layers as input.
   Encourages feature reuse, keeps gradient flow strong with relatively few parameters."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseLayer(nn.Module):
    def __init__(self, in_c, growth, bottleneck=4):
        super().__init__()
        inner = bottleneck * growth
        self.bn1 = nn.BatchNorm2d(in_c)
        self.conv1 = nn.Conv2d(in_c, inner, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(inner)
        self.conv2 = nn.Conv2d(inner, growth, 3, padding=1, bias=False)

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        return torch.cat([x, out], dim=1)


class DenseBlock(nn.Sequential):
    def __init__(self, n_layers, in_c, growth):
        layers = []
        for i in range(n_layers):
            layers.append(DenseLayer(in_c + i * growth, growth))
        super().__init__(*layers)


class Transition(nn.Sequential):
    def __init__(self, in_c, out_c):
        super().__init__(
            nn.BatchNorm2d(in_c), nn.ReLU(True),
            nn.Conv2d(in_c, out_c, 1, bias=False),
            nn.AvgPool2d(2, 2),
        )


class DenseNet(nn.Module):
    def __init__(self, block_cfg=(6, 12, 24, 16), growth=32, init_c=64, n_classes=1000):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, init_c, 7, 2, 3, bias=False),
            nn.BatchNorm2d(init_c), nn.ReLU(True),
            nn.MaxPool2d(3, 2, 1),
        )
        c = init_c
        blocks = []
        for i, n in enumerate(block_cfg):
            blocks.append(DenseBlock(n, c, growth))
            c += n * growth
            if i != len(block_cfg) - 1:
                blocks.append(Transition(c, c // 2))
                c //= 2
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.BatchNorm2d(c), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(c, n_classes),
        )

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


def main():
    x = torch.randn(1, 3, 224, 224)
    print("DenseNet output:", DenseNet(n_classes=10)(x).shape)


if __name__ == "__main__":
    main()
