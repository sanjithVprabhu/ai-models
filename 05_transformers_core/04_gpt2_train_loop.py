"""GPT-2/3-style: pre-norm, weight tying, layernorm before attention/MLP, no biases on LM head.
   Comes with a complete character-level training loop on a tiny text snippet."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalAttn(nn.Module):
    def __init__(self, d, h, T):
        super().__init__()
        self.h = h; self.d_k = d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(T, T)).view(1, 1, T, T))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, self.h, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.h, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.h, self.d_k).transpose(1, 2)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        a = a.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        return self.o((F.softmax(a, -1) @ v).transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self, d, h, T, ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = CausalAttn(d, h, T)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT2(nn.Module):
    def __init__(self, vocab, T=64, d=128, h=4, n=4, ff=512):
        super().__init__()
        self.T = T
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(T, d)
        self.blocks = nn.ModuleList([Block(d, h, T, ff) for _ in range(n)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device).unsqueeze(0))
        for b in self.blocks: x = b(x)
        logits = self.head(self.lnf(x))
        if targets is None: return logits, None
        return logits, F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

    @torch.no_grad()
    def generate(self, idx, max_new, temperature=1.0, top_k=None):
        for _ in range(max_new):
            logits, _ = self(idx[:, -self.T:])
            logits = logits[:, -1] / temperature
            if top_k is not None:
                v, _ = logits.topk(top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, -1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], 1)
        return idx


def main():
    text = ("To be, or not to be: that is the question:\n"
            "Whether 'tis nobler in the mind to suffer\n"
            "The slings and arrows of outrageous fortune,\n"
            "Or to take arms against a sea of troubles,\n"
            "And by opposing end them.\n") * 8
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

    T = 32
    model = GPT2(vocab=len(chars), T=T, d=64, h=4, n=2, ff=256)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(400):
        ix = torch.randint(0, len(data) - T - 1, (16,))
        x = torch.stack([data[i:i + T] for i in ix])
        y = torch.stack([data[i + 1:i + T + 1] for i in ix])
        _, loss = model(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 80 == 0:
            print(f"step {step}  loss={loss.item():.4f}")
    sample = model.generate(torch.tensor([[stoi["T"]]]), max_new=120, top_k=10)[0].tolist()
    print("sample:", "".join(itos[i] for i in sample))


if __name__ == "__main__":
    main()
