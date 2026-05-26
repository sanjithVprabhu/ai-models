"""LeNet-5 (LeCun 1998). The grand-daddy of CNNs. Conv-Pool-Conv-Pool-FC-FC-FC on 32x32 grayscale."""
import torch
import torch.nn as nn


class LeNet5(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5), nn.Tanh(),
            nn.AvgPool2d(2),
            nn.Conv2d(6, 16, kernel_size=5), nn.Tanh(),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 120, kernel_size=5), nn.Tanh(),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(120, 84), nn.Tanh(),
            nn.Linear(84, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def main():
    x = torch.randn(4, 1, 32, 32)
    model = LeNet5()
    y = model(x)
    print("LeNet5 output:", y.shape)  # [4, 10]


if __name__ == "__main__":
    main()
