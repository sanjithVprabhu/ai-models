"""ELECTRA (Clark 2020). Replace masked-token prediction with 'replaced token detection':
   - small Generator (MLM) proposes replacements at the masked positions
   - large Discriminator must predict, per token, whether it was the original or replaced
   Far more sample-efficient than MLM because the loss applies to every token."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
from importlib import import_module

sys.path.append(os.path.dirname(__file__))
BERT = import_module("02_bert").BERT  # type: ignore


class ElectraDiscriminator(nn.Module):
    def __init__(self, vocab, d=128, h=4, n=4, ff=512):
        super().__init__()
        self.encoder = BERT(vocab=vocab, d=d, h=h, n=n, ff=ff)
        self.head = nn.Linear(d, 1)
        # replace the BERT MLM head by reusing the encoder body
        self.d = d

    def forward(self, ids, seg):
        h_pre = self.encoder.emb(ids, seg)
        for L in self.encoder.layers:
            h_pre = L(h_pre)
        return self.head(h_pre).squeeze(-1)


def electra_step(generator: BERT, disc: ElectraDiscriminator, ids, seg, mask_token, vocab, p=0.15):
    labels = ids.clone()
    masked = torch.bernoulli(torch.full(ids.shape, p)).bool()
    ids_g = ids.clone(); ids_g[masked] = mask_token
    g_logits, _ = generator(ids_g, seg)
    g_loss = F.cross_entropy(g_logits[masked], labels[masked])
    # sample replacements from generator
    with torch.no_grad():
        probs = F.softmax(g_logits, -1)
        sampled = torch.multinomial(probs.view(-1, vocab), 1).view_as(ids)
    ids_d = ids.clone()
    ids_d[masked] = sampled[masked]
    is_replaced = (ids_d != ids).float()
    d_logits = disc(ids_d, seg)
    d_loss = F.binary_cross_entropy_with_logits(d_logits, is_replaced)
    return g_loss + 50.0 * d_loss, g_loss.item(), d_loss.item()


def main():
    torch.manual_seed(0)
    vocab, MASK = 200, 199
    G = BERT(vocab=vocab, d=64, h=4, n=2, ff=256)
    D = ElectraDiscriminator(vocab=vocab, d=64, h=4, n=2, ff=256)
    opt = torch.optim.AdamW(list(G.parameters()) + list(D.parameters()), lr=5e-4)
    for step in range(100):
        ids = torch.randint(0, vocab - 1, (4, 16))
        seg = torch.zeros_like(ids)
        loss, gl, dl = electra_step(G, D, ids, seg, MASK, vocab)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 20 == 0:
            print(f"step {step}  g_loss={gl:.3f}  d_loss={dl:.3f}")


if __name__ == "__main__":
    main()
