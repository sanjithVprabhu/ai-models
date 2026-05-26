"""RoBERTa (Liu 2019). Architecturally identical to BERT. Differences are training-only:
   no NSP, dynamic masking (re-sample mask each epoch), larger batches, longer training,
   BPE byte-level tokenization. This file demonstrates the training recipe."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
from importlib import import_module

sys.path.append(os.path.dirname(__file__))
BERT = import_module("02_bert").BERT  # type: ignore


def dynamic_mlm_mask(ids, mask_token, vocab_size, p=0.15):
    """Resample mask each call. 80% [MASK], 10% random, 10% unchanged (BERT recipe)."""
    labels = ids.clone()
    prob = torch.full(ids.shape, p)
    masked = torch.bernoulli(prob).bool()
    labels[~masked] = -100                                # ignore index
    rand = torch.rand(ids.shape)
    ids_out = ids.clone()
    ids_out[masked & (rand < 0.8)] = mask_token
    rep_random = masked & (rand >= 0.8) & (rand < 0.9)
    ids_out[rep_random] = torch.randint(0, vocab_size, ids.shape)[rep_random]
    return ids_out, labels


def main():
    torch.manual_seed(0)
    vocab, MASK = 200, 199
    model = BERT(vocab=vocab, d=64, h=4, n=2, ff=256)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    for step in range(100):
        x = torch.randint(0, vocab - 1, (4, 16))
        x_mlm, y = dynamic_mlm_mask(x, mask_token=MASK, vocab_size=vocab, p=0.15)
        seg = torch.zeros_like(x_mlm)
        logits, _ = model(x_mlm, seg)
        loss = F.cross_entropy(logits.view(-1, vocab), y.view(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 20 == 0:
            print(f"step {step}  MLM_loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
