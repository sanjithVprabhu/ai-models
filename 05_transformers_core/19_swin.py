"""Swin Transformer (Liu 2021). Hierarchical ViT.
   - Window-based attention: do self-attn within MxM windows (linear in #pixels)
   - Shifted windows on alternate blocks to allow cross-window connections
   - Patch-merging layers progressively downsample the feature map (like CNNs)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def window_partition(x, ws):
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, C)


def window_reverse(windows, ws, H, W):
    B = windows.shape[0] // (H * W // ws // ws)
    x = windows.view(B, H // ws, W // ws, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowMHSA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.d_k = h, d // h
        self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, N, self.h, self.d_k).transpose(1, 2)
        k = k.view(B, N, self.h, self.d_k).transpose(1, 2)
        v = v.view(B, N, self.h, self.d_k).transpose(1, 2)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        return self.o((F.softmax(a, -1) @ v).transpose(1, 2).contiguous().view(B, N, C))


class SwinBlock(nn.Module):
    def __init__(self, d, h, ff, ws=4, shift=0):
        super().__init__()
        self.ws, self.shift = ws, shift
        self.ln1 = nn.LayerNorm(d); self.attn = WindowMHSA(d, h)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x, H, W):
        B, _, C = x.shape
        s = self.ln1(x).view(B, H, W, C)
        if self.shift:
            s = torch.roll(s, shifts=(-self.shift, -self.shift), dims=(1, 2))
        win = window_partition(s, self.ws)
        attn = self.attn(win)
        s = window_reverse(attn, self.ws, H, W)
        if self.shift:
            s = torch.roll(s, shifts=(self.shift, self.shift), dims=(1, 2))
        x = x + s.view(B, H * W, C)
        x = x + self.mlp(self.ln2(x))
        return x


class PatchMerging(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.reduce = nn.Linear(4 * d, 2 * d, bias=False)
        self.ln = nn.LayerNorm(4 * d)

    def forward(self, x, H, W):
        B, _, C = x.shape
        x = x.view(B, H, W, C)
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], -1)
        x = x.view(B, -1, 4 * C)
        return self.reduce(self.ln(x)), H // 2, W // 2


class Swin(nn.Module):
    def __init__(self, img=64, patch=4, in_c=3, d=96, h=3, ff=384, n_classes=10, ws=4):
        super().__init__()
        self.embed = nn.Conv2d(in_c, d, patch, patch)
        self.H = self.W = img // patch
        # stage 1
        self.s1 = nn.ModuleList([SwinBlock(d, h, ff, ws, 0), SwinBlock(d, h, ff, ws, ws // 2)])
        self.m1 = PatchMerging(d)
        # stage 2
        d2 = 2 * d
        self.s2 = nn.ModuleList([SwinBlock(d2, h * 2, ff * 2, ws, 0), SwinBlock(d2, h * 2, ff * 2, ws, ws // 2)])
        self.ln = nn.LayerNorm(d2)
        self.head = nn.Linear(d2, n_classes)

    def forward(self, x):
        x = self.embed(x).flatten(2).transpose(1, 2)            # (B, HW, C)
        H, W = self.H, self.W
        for b in self.s1: x = b(x, H, W)
        x, H, W = self.m1(x, H, W)
        for b in self.s2: x = b(x, H, W)
        return self.head(self.ln(x).mean(1))


def main():
    print("Swin logits:", Swin()(torch.randn(2, 3, 64, 64)).shape)


if __name__ == "__main__":
    main()
