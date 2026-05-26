"""Graph Convolutional Network (Kipf & Welling 2016).
   H^(l+1) = sigma( D^{-1/2} (A + I) D^{-1/2} H^(l) W^(l) )."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_adj(A):
    A_hat = A + torch.eye(A.size(0))
    deg = A_hat.sum(1)
    D_inv_sqrt = torch.diag(deg.pow(-0.5))
    return D_inv_sqrt @ A_hat @ D_inv_sqrt


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, X, A_norm):
        return A_norm @ self.W(X)


class GCN(nn.Module):
    def __init__(self, in_dim, hidden, n_classes):
        super().__init__()
        self.l1 = GCNLayer(in_dim, hidden); self.l2 = GCNLayer(hidden, n_classes)

    def forward(self, X, A_norm):
        h = F.relu(self.l1(X, A_norm))
        return self.l2(h, A_norm)


def main():
    torch.manual_seed(0)
    # toy: 5 nodes in a triangle + path
    A = torch.tensor([[0,1,1,0,0],[1,0,1,0,0],[1,1,0,1,0],[0,0,1,0,1],[0,0,0,1,0]], dtype=torch.float32)
    X = torch.eye(5)
    y = torch.tensor([0, 0, 0, 1, 1])
    A_n = normalize_adj(A)
    model = GCN(5, 8, 2)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for ep in range(200):
        logits = model(X, A_n)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 40 == 0:
            print(f"ep {ep}  loss={loss.item():.4f}  acc={(logits.argmax(-1) == y).float().mean().item():.2f}")


if __name__ == "__main__":
    main()
