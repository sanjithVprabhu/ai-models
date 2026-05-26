"""DistilBERT (Sanh 2019). 40% smaller, 60% faster, retains 97% of BERT.
   Knowledge distillation: student matches teacher's soft logits + ground-truth labels +
   cosine alignment of hidden states. We show the training step against a frozen BERT teacher."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
from importlib import import_module

sys.path.append(os.path.dirname(__file__))
BERT = import_module("02_bert").BERT  # type: ignore


def distil_loss(student_logits, teacher_logits, labels, T=2.0, alpha=0.5, beta=0.5):
    ce = F.cross_entropy(student_logits.view(-1, student_logits.size(-1)), labels.view(-1), ignore_index=-100)
    soft = F.kl_div(
        F.log_softmax(student_logits / T, -1),
        F.softmax(teacher_logits / T, -1),
        reduction="batchmean",
    ) * (T * T)
    return alpha * ce + beta * soft


def main():
    torch.manual_seed(0)
    vocab = 200
    teacher = BERT(vocab=vocab, d=128, h=8, n=6, ff=512)  # bigger
    student = BERT(vocab=vocab, d=64, h=4, n=3, ff=256)   # smaller
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()
    opt = torch.optim.AdamW(student.parameters(), lr=5e-4)
    for step in range(100):
        ids = torch.randint(0, vocab, (4, 16))
        seg = torch.zeros_like(ids)
        labels = ids.clone()
        with torch.no_grad():
            t_logits, _ = teacher(ids, seg)
        s_logits, _ = student(ids, seg)
        loss = distil_loss(s_logits, t_logits, labels)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 20 == 0:
            print(f"step {step}  distill_loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
