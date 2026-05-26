"""Deep Belief Network (Hinton 2006): a stack of RBMs trained greedily layer-by-layer.
   Each RBM's hidden activations become the next RBM's visible units."""
import torch
import torch.nn as nn
from importlib import import_module

# reuse RBM from the sibling file
import sys, os
sys.path.append(os.path.dirname(__file__))
RBM = import_module("07_rbm").RBM  # type: ignore


class DBN(nn.Module):
    def __init__(self, sizes=(64, 32, 16)):
        super().__init__()
        self.rbms = nn.ModuleList(
            [RBM(sizes[i], sizes[i + 1]) for i in range(len(sizes) - 1)]
        )

    def pretrain(self, X, epochs=200, k=1, lr=0.05):
        h = X
        for i, rbm in enumerate(self.rbms):
            print(f"=== pretrain RBM {i}: {h.size(1)} -> {rbm.W.size(1)} ===")
            for ep in range(epochs):
                err = rbm.contrastive_divergence(h, k=k, lr=lr)
                if ep % 50 == 0:
                    print(f"  ep {ep}  err={err.item():.4f}")
            with torch.no_grad():
                _, h = rbm.sample_h(h)


def main():
    torch.manual_seed(0)
    X = (torch.rand(256, 64) > 0.5).float()
    dbn = DBN(sizes=(64, 32, 16))
    dbn.pretrain(X, epochs=150)


if __name__ == "__main__":
    main()
