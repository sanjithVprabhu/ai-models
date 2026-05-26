"""End-to-End Memory Network (Sukhbaatar 2015). Multiple hops of attention over an external
   memory of sentences. Used for synthetic Q/A tasks (bAbI). Architectural precursor to attention."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MemNN(nn.Module):
    def __init__(self, vocab, d=32, hops=3, max_mem=20, max_sent_len=10):
        super().__init__()
        self.A = nn.Embedding(vocab, d, padding_idx=0)
        self.B = nn.Embedding(vocab, d, padding_idx=0)
        self.C = nn.Embedding(vocab, d, padding_idx=0)
        self.W = nn.Linear(d, vocab)
        self.hops = hops

    def forward(self, story, question):                        # story: (B, M, L), question: (B, L)
        u = self.B(question).sum(1)                            # (B, d)  bag-of-words
        for _ in range(self.hops):
            m = self.A(story).sum(2)                           # (B, M, d)
            c = self.C(story).sum(2)
            p = F.softmax((m * u.unsqueeze(1)).sum(-1), dim=1) # (B, M)
            o = (p.unsqueeze(-1) * c).sum(1)
            u = u + o
        return self.W(u)


def main():
    torch.manual_seed(0)
    V = 50
    story = torch.randint(0, V, (4, 6, 8))
    q = torch.randint(0, V, (4, 5))
    print("MemNet logits:", MemNN(V)(story, q).shape)  # (4, V)


if __name__ == "__main__":
    main()
