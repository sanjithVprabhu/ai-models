"""GraphSAGE (Hamilton 2017). Inductive: for each node v, sample a fixed-size set of
   neighbors, aggregate their features, concatenate with v's feature, project, normalize."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import random


class SAGELayer(nn.Module):
    def __init__(self, in_dim, out_dim, aggregator="mean"):
        super().__init__()
        self.W = nn.Linear(2 * in_dim, out_dim)
        self.agg = aggregator

    def forward(self, h, neigh_h):                              # neigh_h: (N, K, d_in)
        if self.agg == "mean":
            agg = neigh_h.mean(1)
        elif self.agg == "max":
            agg = neigh_h.max(1).values
        else:
            agg = neigh_h.sum(1)
        return F.normalize(F.relu(self.W(torch.cat([h, agg], -1))), dim=-1)


def sample_neighbors(adj_lists, K=3):
    """For each node, sample K neighbors (with replacement) -> list of (N, K)."""
    return [random.choices(neigh if neigh else [i], k=K) for i, neigh in enumerate(adj_lists)]


class GraphSAGE(nn.Module):
    def __init__(self, in_dim, hidden, n_classes):
        super().__init__()
        self.l1 = SAGELayer(in_dim, hidden)
        self.l2 = SAGELayer(hidden, hidden)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, X, adj_lists, K=3):
        # 1st hop sampling
        ne1 = torch.tensor(sample_neighbors(adj_lists, K))
        h1 = self.l1(X, X[ne1])
        ne2 = torch.tensor(sample_neighbors(adj_lists, K))
        h2 = self.l2(h1, h1[ne2])
        return self.head(h2)


def main():
    random.seed(0); torch.manual_seed(0)
    adj_lists = [[1, 2], [0, 2], [0, 1, 3], [2, 4], [3]]
    X = torch.eye(5); y = torch.tensor([0, 0, 0, 1, 1])
    m = GraphSAGE(5, 16, 2)
    opt = torch.optim.Adam(m.parameters(), lr=0.02)
    for ep in range(200):
        logits = m(X, adj_lists)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 40 == 0:
            print(f"ep {ep}  loss={loss.item():.4f}  acc={(logits.argmax(-1) == y).float().mean().item():.2f}")


if __name__ == "__main__":
    main()
