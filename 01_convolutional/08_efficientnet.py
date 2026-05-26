"""EfficientNet-B0 (Tan & Le 2019). MBConv = MobileNetV2 InvertedResidual + Squeeze-Excitation.
   Compound scaling jointly grows depth, width, resolution; here we just build the B0 backbone."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcite(nn.Module):
    def __init__(self, channels, se_ratio=0.25):
        super().__init__()
        h = max(1, int(channels * se_ratio))
        self.fc1 = nn.Conv2d(channels, h, 1)
        self.fc2 = nn.Conv2d(h, channels, 1)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = F.silu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s


class MBConv(nn.Module):
    def __init__(self, in_c, out_c, k, stride, expand, se_ratio=0.25):
        super().__init__()
        h = in_c * expand
        self.use_res = stride == 1 and in_c == out_c
        layers = []
        if expand != 1:
            layers += [nn.Conv2d(in_c, h, 1, bias=False), nn.BatchNorm2d(h), nn.SiLU(True)]
        layers += [
            nn.Conv2d(h, h, k, stride=stride, padding=k // 2, groups=h, bias=False),
            nn.BatchNorm2d(h), nn.SiLU(True),
            SqueezeExcite(h, se_ratio),
            nn.Conv2d(h, out_c, 1, bias=False), nn.BatchNorm2d(out_c),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_res else out


class EfficientNetB0(nn.Module):
    # (expand, out, n, stride, kernel)
    CFG = [(1, 16, 1, 1, 3), (6, 24, 2, 2, 3), (6, 40, 2, 2, 5),
           (6, 80, 3, 2, 3), (6, 112, 3, 1, 5), (6, 192, 4, 2, 5), (6, 320, 1, 1, 3)]

    def __init__(self, n_classes=1000):
        super().__init__()
        layers = [nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(True)]
        in_c = 32
        for e, c, n, s, k in self.CFG:
            for i in range(n):
                layers.append(MBConv(in_c, c, k, s if i == 0 else 1, e))
                in_c = c
        layers += [nn.Conv2d(in_c, 1280, 1, bias=False), nn.BatchNorm2d(1280), nn.SiLU(True)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.2), nn.Linear(1280, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def main():
    print("EfficientNet-B0 output:", EfficientNetB0(10)(torch.randn(1, 3, 224, 224)).shape)


if __name__ == "__main__":
    main()
