"""Encoder-Decoder Seq2Seq (Sutskever 2014) for machine translation.
   Encoder LSTM compresses the source into a final hidden state;
   decoder LSTM is initialized from it and generates the target step-by-step
   with teacher forcing during training."""
import random
import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.rnn = nn.LSTM(emb_dim, hid_dim, batch_first=True)

    def forward(self, src):
        _, (h, c) = self.rnn(self.emb(src))
        return h, c


class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.rnn = nn.LSTM(emb_dim, hid_dim, batch_first=True)
        self.out = nn.Linear(hid_dim, vocab_size)

    def forward(self, token, h, c):  # token: (B, 1)
        emb = self.emb(token)
        out, (h, c) = self.rnn(emb, (h, c))
        return self.out(out.squeeze(1)), h, c


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, emb=32, hid=64):
        super().__init__()
        self.encoder = Encoder(src_vocab, emb, hid)
        self.decoder = Decoder(tgt_vocab, emb, hid)
        self.tgt_vocab = tgt_vocab

    def forward(self, src, tgt, teacher_forcing=0.5):
        B, T = tgt.shape
        h, c = self.encoder(src)
        inp = tgt[:, :1]                               # <bos>
        outputs = torch.zeros(B, T, self.tgt_vocab, device=src.device)
        for t in range(1, T):
            logits, h, c = self.decoder(inp, h, c)
            outputs[:, t] = logits
            use_tf = random.random() < teacher_forcing
            inp = tgt[:, t:t + 1] if use_tf else logits.argmax(-1, keepdim=True)
        return outputs


def main():
    torch.manual_seed(0)
    src = torch.randint(1, 20, (4, 8))
    tgt = torch.randint(1, 25, (4, 10))
    model = Seq2Seq(src_vocab=20, tgt_vocab=25)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for ep in range(50):
        out = model(src, tgt)  # (B, T, V)
        loss = nn.functional.cross_entropy(out[:, 1:].reshape(-1, 25), tgt[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 0:
            print(f"epoch {ep}  loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
