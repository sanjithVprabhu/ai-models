"""Message Passing Neural Network (Gilmer 2017). General framework that subsumes most GNNs.
   For T rounds:  m_i^{t+1} = sum_{j in N(i)} M(h_i^t, h_j^t, e_ij)
                  h_i^{t+1} = U(h_i^t, m_i^{t+1})
   Then a readout R({h_i^T}) -> graph-level prediction."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MessageFn(nn.Module):
    def __init__(self, h_dim, e_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * h_dim + e_dim, h_dim), nn.ReLU(),
                                 nn.Linear(h_dim, h_dim))

    def forward(self, h_i, h_j, e_ij):
        return self.net(torch.cat([h_i, h_j, e_ij], -1))


class MPNN(nn.Module):
    def __init__(self, in_dim, h_dim, e_dim, n_classes, T=3):
        super().__init__()
        self.embed = nn.Linear(in_dim, h_dim)
        self.msg = MessageFn(h_dim, e_dim)
        self.update = nn.GRUCell(h_dim, h_dim)
        self.readout = nn.Sequential(nn.Linear(h_dim, h_dim), nn.ReLU(), nn.Linear(h_dim, n_classes))
        self.T = T

    def forward(self, X, edges, e_attr):                       # edges: (E,2), e_attr: (E, e_dim)
        h = self.embed(X)
        for _ in range(self.T):
            src, dst = edges[:, 0], edges[:, 1]
            msgs = self.msg(h[dst], h[src], e_attr)            # message from src -> dst
            # aggregate sum per dst node
            agg = torch.zeros_like(h).index_add_(0, dst, msgs)
            h = self.update(agg, h)
        graph_emb = h.mean(0, keepdim=True)
        return self.readout(graph_emb)


def main():
    torch.manual_seed(0)
    X = torch.randn(5, 4)
    edges = torch.tensor([[0,1],[1,0],[1,2],[2,1],[2,3],[3,2],[3,4],[4,3]])
    e_attr = torch.randn(edges.size(0), 3)
    m = MPNN(in_dim=4, h_dim=16, e_dim=3, n_classes=2, T=3)
    logits = m(X, edges, e_attr)
    print("graph-level logits:", logits.shape)


if __name__ == "__main__":
    main()
