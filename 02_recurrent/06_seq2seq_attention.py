"""Bahdanau attention (2014). Decoder, at each step, computes a context vector as
   sum_i alpha_i * h_enc_i, where alpha = softmax(v^T tanh(W_h h_dec + W_s h_enc)).
   Solved the fixed-bottleneck issue of plain seq2seq, paving the way for Transformer."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, vocab, emb=32, hid=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.rnn = nn.GRU(emb, hid, bidirectional=True, batch_first=True)
        self.bridge = nn.Linear(2 * hid, hid)

    def forward(self, src):
        out, h = self.rnn(self.emb(src))  # out: (B,T,2H)
        h = torch.tanh(self.bridge(torch.cat([h[0], h[1]], -1)))  # (B,H)
        return out, h


class BahdanauAttention(nn.Module):
    def __init__(self, hid):
        super().__init__()
        self.W_s = nn.Linear(2 * hid, hid, bias=False)
        self.W_h = nn.Linear(hid, hid, bias=False)
        self.v = nn.Linear(hid, 1, bias=False)

    def forward(self, dec_h, enc_outs):                # dec_h:(B,H), enc_outs:(B,T,2H)
        score = self.v(torch.tanh(self.W_h(dec_h).unsqueeze(1) + self.W_s(enc_outs))).squeeze(-1)
        alpha = F.softmax(score, dim=-1)               # (B,T)
        ctx = torch.bmm(alpha.unsqueeze(1), enc_outs).squeeze(1)  # (B,2H)
        return ctx, alpha


class Decoder(nn.Module):
    def __init__(self, vocab, emb=32, hid=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.attn = BahdanauAttention(hid)
        self.rnn = nn.GRU(emb + 2 * hid, hid, batch_first=True)
        self.out = nn.Linear(hid + 2 * hid + emb, vocab)

    def forward(self, token, h, enc_outs):
        emb = self.emb(token)                          # (B,1,E)
        ctx, _ = self.attn(h, enc_outs)
        inp = torch.cat([emb, ctx.unsqueeze(1)], -1)
        _, h_new = self.rnn(inp, h.unsqueeze(0))
        h_new = h_new.squeeze(0)
        logits = self.out(torch.cat([h_new, ctx, emb.squeeze(1)], -1))
        return logits, h_new


class Seq2SeqAttn(nn.Module):
    def __init__(self, src_v, tgt_v, emb=32, hid=64):
        super().__init__()
        self.enc = Encoder(src_v, emb, hid)
        self.dec = Decoder(tgt_v, emb, hid)
        self.tgt_v = tgt_v

    def forward(self, src, tgt):
        enc_outs, h = self.enc(src)
        B, T = tgt.shape
        outs = torch.zeros(B, T, self.tgt_v, device=src.device)
        inp = tgt[:, :1]
        for t in range(1, T):
            logits, h = self.dec(inp, h, enc_outs)
            outs[:, t] = logits
            inp = tgt[:, t:t + 1]  # teacher forcing
        return outs


def main():
    torch.manual_seed(0)
    src = torch.randint(1, 20, (4, 8))
    tgt = torch.randint(1, 25, (4, 10))
    model = Seq2SeqAttn(20, 25)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for ep in range(50):
        out = model(src, tgt)
        loss = F.cross_entropy(out[:, 1:].reshape(-1, 25), tgt[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 0:
            print(f"epoch {ep}  loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
