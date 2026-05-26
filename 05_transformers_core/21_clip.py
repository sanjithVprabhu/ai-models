"""CLIP (Radford 2021). Contrastive Language-Image Pretraining.
   Image encoder (ViT) + Text encoder (Transformer). Train so the matched (image, text) pair
   has high cosine similarity (relative to all other pairs in the batch).
   Symmetric InfoNCE loss over rows and columns of the similarity matrix."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
from importlib import import_module
sys.path.append(os.path.dirname(__file__))
ViT = import_module("18_vit").ViT  # type: ignore


class TextEncoder(nn.Module):
    def __init__(self, vocab=49408, d=256, h=8, n=6, ff=1024, max_len=77):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        layer = nn.TransformerEncoderLayer(d, h, ff, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, n)
        self.ln_final = nn.LayerNorm(d)

    def forward(self, ids):
        x = self.tok(ids) + self.pos[:, :ids.size(1)]
        mask = nn.Transformer.generate_square_subsequent_mask(ids.size(1)).to(ids.device)
        x = self.transformer(x, mask=mask)
        # use the EOT position embedding (last token) - here we take last
        return self.ln_final(x[:, -1])


class CLIP(nn.Module):
    def __init__(self, embed_dim=128, vocab=200, img_size=64, patch=8):
        super().__init__()
        self.vit = ViT(img=img_size, patch=patch, d=128, h=4, n=4, ff=512, n_classes=embed_dim)
        self.text = TextEncoder(vocab=vocab, d=128, h=4, n=2, ff=512, max_len=32)
        self.image_proj = nn.Linear(embed_dim, embed_dim)
        self.text_proj = nn.Linear(128, embed_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

    def encode_image(self, img):
        return F.normalize(self.image_proj(self.vit(img)), dim=-1)

    def encode_text(self, ids):
        return F.normalize(self.text_proj(self.text(ids)), dim=-1)

    def forward(self, img, ids):
        I = self.encode_image(img)
        T = self.encode_text(ids)
        scale = self.logit_scale.exp().clamp(max=100)
        logits_per_image = scale * I @ T.t()
        logits_per_text = logits_per_image.t()
        targets = torch.arange(img.size(0), device=img.device)
        loss = (F.cross_entropy(logits_per_image, targets) +
                F.cross_entropy(logits_per_text, targets)) / 2
        return loss, logits_per_image


def main():
    model = CLIP()
    img = torch.randn(4, 3, 64, 64)
    txt = torch.randint(0, 200, (4, 16))
    loss, sim = model(img, txt)
    print("CLIP loss:", loss.item(), "  sim matrix:", sim.shape)


if __name__ == "__main__":
    main()
