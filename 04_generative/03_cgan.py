"""Conditional GAN (Mirza & Osindero 2014). Both G and D are conditioned on a class label y;
   concatenate label embedding to z and to x (or to feature map)."""
import torch
import torch.nn as nn


class CG(nn.Module):
    def __init__(self, z=64, n_classes=10, out=784):
        super().__init__()
        self.label_emb = nn.Embedding(n_classes, n_classes)
        self.net = nn.Sequential(
            nn.Linear(z + n_classes, 256), nn.LeakyReLU(0.2, True),
            nn.Linear(256, 512), nn.LeakyReLU(0.2, True),
            nn.Linear(512, out), nn.Tanh(),
        )

    def forward(self, z, y):
        return self.net(torch.cat([z, self.label_emb(y)], -1))


class CD(nn.Module):
    def __init__(self, in_=784, n_classes=10):
        super().__init__()
        self.label_emb = nn.Embedding(n_classes, n_classes)
        self.net = nn.Sequential(
            nn.Linear(in_ + n_classes, 512), nn.LeakyReLU(0.2, True),
            nn.Linear(512, 256), nn.LeakyReLU(0.2, True),
            nn.Linear(256, 1),
        )

    def forward(self, x, y):
        return self.net(torch.cat([x, self.label_emb(y)], -1))


def main():
    g, d = CG(), CD()
    z = torch.randn(8, 64)
    y = torch.randint(0, 10, (8,))
    fake = g(z, y)
    print("fake:", fake.shape, "  D:", d(fake, y).shape)


if __name__ == "__main__":
    main()
