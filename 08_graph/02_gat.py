"""Graph Attention Network (Velickovic 2018).
   alpha_ij = softmax_j( leakyReLU( a^T [W h_i || W h_j] ) ) restricted to neighbors of i.
   h_i' = sigma( sum_{j in N(i)} alpha_ij W h_j )."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, n_heads=4, concat=True):
        super().__init__()
        self.h, self.out = n_heads, out_dim
        self.W = nn.Linear(in_dim, out_dim * n_heads, bias=False)
        self.a_src = nn.Parameter(torch.randn(n_heads, out_dim))
        self.a_dst = nn.Parameter(torch.randn(n_heads, out_dim))
        self.concat = concat

    def forward(self, X, A):
        N = X.size(0)
        h = self.W(X).view(N, self.h, self.out)                 # (N, H, out)
        # attention logits between every pair
        e_src = (h * self.a_src).sum(-1)                        # (N, H)
        e_dst = (h * self.a_dst).sum(-1)                        # (N, H)
        e = e_src.unsqueeze(1) + e_dst.unsqueeze(0)             # (N, N, H)
        e = F.leaky_relu(e, 0.2)
        mask = A.unsqueeze(-1).bool() | torch.eye(N).unsqueeze(-1).bool()
        e = e.masked_fill(~mask, -1e9)
        alpha = F.softmax(e, dim=1)                             # over neighbors of i
        out = torch.einsum("ijh,jhd->ihd", alpha, h)
        if self.concat:
            return out.reshape(N, self.h * self.out)
        return out.mean(1)


class GAT(nn.Module):
    def __init__(self, in_dim, hidden, n_classes, heads=4):
        super().__init__()
        self.l1 = GATLayer(in_dim, hidden, heads, concat=True)
        self.l2 = GATLayer(hidden * heads, n_classes, 1, concat=False)

    def forward(self, X, A):
        h = F.elu(self.l1(X, A))
        return self.l2(h, A)


def main():
    A = torch.tensor([[0,1,1,0,0],[1,0,1,0,0],[1,1,0,1,0],[0,0,1,0,1],[0,0,0,1,0]], dtype=torch.float32)
    X = torch.eye(5); y = torch.tensor([0, 0, 0, 1, 1])
    m = GAT(5, 8, 2, heads=4)
    opt = torch.optim.Adam(m.parameters(), lr=0.02)
    for ep in range(200):
        logits = m(X, A); loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 40 == 0:
            print(f"ep {ep}  loss={loss.item():.4f}  acc={(logits.argmax(-1) == y).float().mean().item():.2f}")


if __name__ == "__main__":
    main()
