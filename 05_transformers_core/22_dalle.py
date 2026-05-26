"""DALL-E (Ramesh 2021). Two-stage text-to-image:
   1) Train a discrete VAE (dVAE) that encodes images into a grid of discrete tokens
   2) Train a *single* causal transformer on the concatenation [text tokens; image tokens],
      learning to predict the next token autoregressively.
   We provide the dVAE + the transformer architecture; image tokenization is via straight-through
   Gumbel-softmax for differentiability."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscreteVAE(nn.Module):
    def __init__(self, n_tokens=512, codebook_dim=64, img_c=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(img_c, 64, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(128, n_tokens, 1),                       # logits over codebook
        )
        self.codebook = nn.Embedding(n_tokens, codebook_dim)
        self.decoder = nn.Sequential(
            nn.Conv2d(codebook_dim, 128, 1), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(64, img_c, 4, 2, 1),
        )
        self.n_tokens = n_tokens

    def forward(self, x, tau=1.0):
        logits = self.encoder(x)                                # (B, K, h, w)
        one_hot = F.gumbel_softmax(logits, tau=tau, hard=True, dim=1)
        z = torch.einsum("bkhw,kd->bdhw", one_hot, self.codebook.weight)
        return self.decoder(z), logits

    def encode_indices(self, x):
        return self.encoder(x).argmax(1)                        # (B, h, w)


class CausalTransformer(nn.Module):
    def __init__(self, vocab, max_len, d=256, h=8, n=6, ff=1024):
        super().__init__()
        self.tok = nn.Embedding(vocab, d); self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, h, ff, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, n)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.max_len = max_len

    def forward(self, ids):
        T = ids.size(1)
        x = self.tok(ids) + self.pos(torch.arange(T, device=ids.device).unsqueeze(0))
        mask = nn.Transformer.generate_square_subsequent_mask(T).to(ids.device)
        return self.head(self.transformer(x, mask=mask))


class DALLE(nn.Module):
    def __init__(self, text_vocab=10000, img_vocab=512, text_len=32, img_tokens=16 * 16):
        super().__init__()
        self.dvae = DiscreteVAE(n_tokens=img_vocab)
        total_vocab = text_vocab + img_vocab
        self.text_vocab, self.img_vocab = text_vocab, img_vocab
        self.transformer = CausalTransformer(total_vocab, text_len + img_tokens)

    def forward(self, text_ids, img):
        b = img.size(0)
        img_idx = self.dvae.encode_indices(img).flatten(1) + self.text_vocab
        seq = torch.cat([text_ids, img_idx], dim=1)
        logits = self.transformer(seq)
        targets = seq[:, 1:]
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), targets.reshape(-1))
        return loss


def main():
    model = DALLE(text_vocab=200, img_vocab=128, text_len=16, img_tokens=8 * 8)
    text = torch.randint(0, 200, (2, 16))
    img = torch.randn(2, 3, 32, 32)
    print("DALL-E loss:", model(text, img).item())


if __name__ == "__main__":
    main()
