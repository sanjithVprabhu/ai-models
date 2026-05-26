"""DETR (Carion 2020). End-to-end detection as set prediction:
   - CNN backbone produces feature map
   - Transformer encoder over flattened features
   - Decoder uses N learnable 'object queries'; outputs N (class, box) predictions
   - Bipartite (Hungarian) matching loss against ground truth.
   We build the architecture; the matcher is a function for clarity."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNBackbone(nn.Module):
    def __init__(self, out_c=256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(True),
            nn.Conv2d(128, 256, 3, 2, 1), nn.ReLU(True),
            nn.Conv2d(256, out_c, 1),
        )

    def forward(self, x): return self.body(x)


def sinusoidal(T, d):
    pe = torch.zeros(T, d); pos = torch.arange(T).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    return pe


class TransformerDETR(nn.Module):
    def __init__(self, d=256, h=8, n_enc=6, n_dec=6, ff=2048, n_queries=100, n_classes=91):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(d, h, ff, batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, n_enc)
        dec_layer = nn.TransformerDecoderLayer(d, h, ff, batch_first=True)
        self.dec = nn.TransformerDecoder(dec_layer, n_dec)
        self.query_embed = nn.Embedding(n_queries, d)
        self.class_head = nn.Linear(d, n_classes + 1)            # +1 for "no object"
        self.bbox_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(True), nn.Linear(d, 4))

    def forward(self, feats):                                    # feats: (B, D, H, W)
        B, D, H, W = feats.shape
        src = feats.flatten(2).transpose(1, 2)                   # (B, HW, D)
        pos = sinusoidal(H * W, D).unsqueeze(0).to(feats.device)
        mem = self.enc(src + pos)
        q = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        out = self.dec(q, mem)
        return self.class_head(out), self.bbox_head(out).sigmoid()  # (B, N, C+1), (B, N, 4)


class DETR(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = CNNBackbone(256)
        self.tr = TransformerDETR()

    def forward(self, x):
        return self.tr(self.backbone(x))


def main():
    cls, box = DETR()(torch.randn(2, 3, 256, 256))
    print("class logits:", cls.shape, "  boxes:", box.shape)  # (2,100,92), (2,100,4)


if __name__ == "__main__":
    main()
