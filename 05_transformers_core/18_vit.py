"""Vision Transformer (Dosovitskiy 2020).
   1) Split image into PxP patches -> flatten -> linear project to D
   2) Prepend a learnable [CLS] token; add learned positional embeddings
   3) Standard transformer encoder
   4) Classify from [CLS] representation"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch=16, in_c=3, d=768):
        super().__init__()
        self.n_patches = (img_size // patch) ** 2
        self.proj = nn.Conv2d(in_c, d, kernel_size=patch, stride=patch)

    def forward(self, x):                                       # (B, C, H, W)
        return self.proj(x).flatten(2).transpose(1, 2)          # (B, N, D)


class MHSA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.d_k = h, d // h
        self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, self.h, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.h, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.h, self.d_k).transpose(1, 2)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        return self.o((F.softmax(a, -1) @ v).transpose(1, 2).contiguous().view(B, T, C))


class ViTBlock(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.attn = MHSA(d, h)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class ViT(nn.Module):
    def __init__(self, img=224, patch=16, in_c=3, n_classes=1000, d=384, h=6, n=8, ff=1536):
        super().__init__()
        self.patch_embed = PatchEmbed(img, patch, in_c, d)
        n_patches = self.patch_embed.n_patches
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, n_patches + 1, d))
        self.blocks = nn.ModuleList([ViTBlock(d, h, ff) for _ in range(n)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        B = x.size(0)
        x = self.patch_embed(x)
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos
        for b in self.blocks: x = b(x)
        return self.head(self.ln_f(x[:, 0]))


def main():
    print("ViT logits:", ViT(img=64, patch=8, d=128, h=4, n=4, ff=512, n_classes=10)(torch.randn(2, 3, 64, 64)).shape)


if __name__ == "__main__":
    main()
