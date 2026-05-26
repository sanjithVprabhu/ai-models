"""ResNet (He 2015). Residual connection y = F(x) + x lets us train >100-layer nets.
   Two block flavors: BasicBlock (used by ResNet-18/34) and Bottleneck (50/101/152)."""
import torch
import torch.nn as nn


def conv3x3(in_c, out_c, stride=1):
    return nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_c, out_c, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(in_c, out_c, stride)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = conv3x3(out_c, out_c)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_c, out_c, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.conv3 = nn.Conv2d(out_c, out_c * 4, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_c * 4)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class ResNet(nn.Module):
    def __init__(self, block, layers, n_classes=1000):
        super().__init__()
        self.in_c = 64
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(3, 2, 1),
        )
        self.layer1 = self._make(block, 64, layers[0])
        self.layer2 = self._make(block, 128, layers[1], stride=2)
        self.layer3 = self._make(block, 256, layers[2], stride=2)
        self.layer4 = self._make(block, 512, layers[3], stride=2)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Linear(512 * block.expansion, n_classes))

    def _make(self, block, planes, n_blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_c != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_c, planes * block.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.in_c, planes, stride, downsample)]
        self.in_c = planes * block.expansion
        for _ in range(1, n_blocks):
            layers.append(block(self.in_c, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        return self.head(x)


def resnet18(n_classes=1000): return ResNet(BasicBlock, [2, 2, 2, 2], n_classes)
def resnet50(n_classes=1000): return ResNet(Bottleneck, [3, 4, 6, 3], n_classes)


def main():
    x = torch.randn(1, 3, 224, 224)
    print("ResNet-18:", resnet18(10)(x).shape)
    print("ResNet-50:", resnet50(10)(x).shape)


if __name__ == "__main__":
    main()
