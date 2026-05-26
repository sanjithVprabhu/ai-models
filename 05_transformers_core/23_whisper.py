"""Whisper (Radford 2022). Encoder-decoder transformer for speech.
   - Audio -> log-Mel spectrogram (~80 mels) -> 2 conv1d stem (stride 2) -> sinusoidal PE
   - Encoder: standard transformer encoder
   - Decoder: standard causal transformer over BPE text tokens, cross-attends to encoder."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal(T, d):
    pe = torch.zeros(T, d); pos = torch.arange(T).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    return pe


class AudioEncoder(nn.Module):
    def __init__(self, n_mels=80, d=256, n_layers=4, h=4, ff=1024, n_ctx=1500):
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, d, 3, padding=1)
        self.conv2 = nn.Conv1d(d, d, 3, stride=2, padding=1)
        self.register_buffer("pe", sinusoidal(n_ctx, d))
        layer = nn.TransformerEncoderLayer(d, h, ff, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers)
        self.ln = nn.LayerNorm(d)

    def forward(self, mel):                                 # (B, n_mels, T)
        x = F.gelu(self.conv1(mel))
        x = F.gelu(self.conv2(x))                           # (B, d, T/2)
        x = x.transpose(1, 2)                               # (B, T', d)
        x = x + self.pe[:x.size(1)]
        return self.ln(self.transformer(x))


class TextDecoder(nn.Module):
    def __init__(self, vocab, d=256, n_layers=4, h=4, ff=1024, n_ctx=448):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(1, n_ctx, d))
        layer = nn.TransformerDecoderLayer(d, h, ff, batch_first=True)
        self.transformer = nn.TransformerDecoder(layer, n_layers)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, ids, audio_features):
        T = ids.size(1)
        x = self.tok(ids) + self.pos[:, :T]
        causal = nn.Transformer.generate_square_subsequent_mask(T).to(ids.device)
        out = self.transformer(x, audio_features, tgt_mask=causal)
        return self.head(self.ln(out))


class Whisper(nn.Module):
    def __init__(self, vocab=51865, n_mels=80):
        super().__init__()
        self.encoder = AudioEncoder(n_mels=n_mels)
        self.decoder = TextDecoder(vocab=vocab)

    def forward(self, mel, ids):
        return self.decoder(ids, self.encoder(mel))


def main():
    model = Whisper(vocab=200)
    mel = torch.randn(2, 80, 400)
    ids = torch.randint(0, 200, (2, 24))
    print("Whisper logits:", model(mel, ids).shape)


if __name__ == "__main__":
    main()
