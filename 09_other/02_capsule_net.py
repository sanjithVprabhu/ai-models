"""Capsule Network (Sabour, Frosst, Hinton 2017). Vector-valued 'capsules' replace scalar
   neurons; agreement between predictions is computed via 'dynamic routing-by-agreement'.
   Squash nonlinearity: squash(s) = (||s||^2 / (1+||s||^2)) * (s/||s||)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def squash(s, dim=-1):
    norm2 = (s * s).sum(dim, keepdim=True)
    return (norm2 / (1 + norm2)) * (s / (norm2.sqrt() + 1e-9))


class PrimaryCaps(nn.Module):
    def __init__(self, in_c=256, cap_dim=8, n_caps=32, kernel=9, stride=2):
        super().__init__()
        self.conv = nn.Conv2d(in_c, cap_dim * n_caps, kernel, stride=stride)
        self.cap_dim = cap_dim

    def forward(self, x):
        out = self.conv(x)                                   # (B, cap_dim * n_caps, h, w)
        B = out.size(0)
        out = out.view(B, -1, self.cap_dim)                  # (B, N_in, cap_dim)
        return squash(out)


class DigitCaps(nn.Module):
    def __init__(self, n_in_caps, in_dim=8, n_out_caps=10, out_dim=16, n_iters=3):
        super().__init__()
        self.W = nn.Parameter(0.01 * torch.randn(n_in_caps, n_out_caps, out_dim, in_dim))
        self.n_iters = n_iters
        self.n_in, self.n_out = n_in_caps, n_out_caps

    def forward(self, u):                                    # (B, N_in, in_dim)
        B = u.size(0)
        u_hat = torch.einsum("ijkd,bid->bijk", self.W, u)     # (B, N_in, N_out, out_dim)
        b = torch.zeros(B, self.n_in, self.n_out, device=u.device)
        for _ in range(self.n_iters):
            c = F.softmax(b, dim=2).unsqueeze(-1)             # (B, N_in, N_out, 1)
            s = (c * u_hat).sum(dim=1)                        # (B, N_out, out_dim)
            v = squash(s, dim=-1)
            b = b + (u_hat * v.unsqueeze(1)).sum(-1)
        return v


class CapsuleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 256, 9, stride=1)
        self.primary = PrimaryCaps(in_c=256)
        # output shape after primary on 28x28 input: 6x6 spatial * 32 caps = 1152
        self.digit = DigitCaps(n_in_caps=1152, in_dim=8, n_out_caps=10, out_dim=16)

    def forward(self, x):
        h = F.relu(self.conv1(x))
        u = self.primary(h)
        v = self.digit(u)                                    # (B, 10, 16)
        return v.norm(dim=-1)                                 # class probabilities (length of capsule)


def main():
    print("CapsNet output:", CapsuleNet()(torch.randn(2, 1, 28, 28)).shape)  # (2, 10)


if __name__ == "__main__":
    main()
