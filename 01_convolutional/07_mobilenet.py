"""MobileNetV2 (Sandler 2018). Mobile-friendly: depthwise-separable convs + inverted residuals.
   Each block: 1x1 expand -> 3x3 depthwise -> 1x1 project (linear).  Shortcut when in==out and stride=1."""
import torch
import torch.nn as nn


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_c, out_c, kernel_size=3, stride=1, groups=1):
        pad = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(in_c, out_c, kernel_size, stride, pad, groups=groups, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    def __init__(self, in_c, out_c, stride, expand_ratio):
        super().__init__()
        hidden = in_c * expand_ratio
        self.use_res = stride == 1 and in_c == out_c
        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(in_c, hidden, 1))
        layers += [
            ConvBNReLU(hidden, hidden, 3, stride=stride, groups=hidden),  # depthwise
            nn.Conv2d(hidden, out_c, 1, bias=False),                       # linear project
            nn.BatchNorm2d(out_c),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_res else out


class MobileNetV2(nn.Module):
    # (t, c, n, s)
    CONFIG = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2),
              (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]

    def __init__(self, n_classes=1000):
        super().__init__()
        layers = [ConvBNReLU(3, 32, stride=2)]
        in_c = 32
        for t, c, n, s in self.CONFIG:
            for i in range(n):
                layers.append(InvertedResidual(in_c, c, s if i == 0 else 1, t))
                in_c = c
        layers.append(ConvBNReLU(in_c, 1280, 1))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.2), nn.Linear(1280, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def main():
    print("MobileNetV2 output:", MobileNetV2(n_classes=10)(torch.randn(1, 3, 224, 224)).shape)


if __name__ == "__main__":
    main()
