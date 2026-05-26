"""Mamba-2 (Dao & Gu 2024). State Space Duality (SSD):
   - SSM with structured A (scalar-times-identity per head) makes the recurrence equivalent
     to a special kind of (linear-time) attention.
   - This lets Mamba-2 use tensor-core matmul kernels (much faster than Mamba-1's scan).
   We implement the simplified head-wise scalar-A SSM."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SSDLayer(nn.Module):
    def __init__(self, d_model, n_heads=8, d_state=64, expand=2):
        super().__init__()
        self.h = n_heads
        d_inner = expand * d_model
        self.d_head = d_inner // n_heads
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.A_log = nn.Parameter(torch.zeros(n_heads))   # scalar per head
        self.B_proj = nn.Linear(d_model, n_heads * d_state, bias=False)
        self.C_proj = nn.Linear(d_model, n_heads * d_state, bias=False)
        self.dt_proj = nn.Linear(d_model, n_heads, bias=True)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x):                                       # (B, T, D)
        B, T, _ = x.shape
        xz = self.in_proj(x).chunk(2, -1)
        x_in, z = xz
        x_in = x_in.view(B, T, self.h, self.d_head)
        # input-dependent dt, B, C
        dt = F.softplus(self.dt_proj(x))                        # (B, T, H)
        Bt = self.B_proj(x).view(B, T, self.h, self.d_state)
        Ct = self.C_proj(x).view(B, T, self.h, self.d_state)
        A = -torch.exp(self.A_log)                              # (H,)
        # discretize: a = exp(dt*A) (scalar per head); B_bar = dt*Bt
        a = torch.exp(dt * A)                                   # (B, T, H)
        # state: (B, H, d_head, d_state)
        h = torch.zeros(B, self.h, self.d_head, self.d_state, device=x.device)
        out = []
        for t in range(T):
            # x_in[:,t]: (B,H,d_head); Bt[:,t]: (B,H,d_state); -> outer (B,H,d_head,d_state)
            outer = x_in[:, t].unsqueeze(-1) * Bt[:, t].unsqueeze(2) * dt[:, t].view(B, self.h, 1, 1)
            h = a[:, t].view(B, self.h, 1, 1) * h + outer
            y_t = (h * Ct[:, t].unsqueeze(2)).sum(-1)            # (B, H, d_head)
            out.append(y_t.reshape(B, -1))
        y = torch.stack(out, dim=1) * F.silu(z)
        return self.out_proj(y)


class Mamba2Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ssd = SSDLayer(d)

    def forward(self, x): return x + self.ssd(self.norm(x))


class Mamba2(nn.Module):
    def __init__(self, vocab, d=128, n=4):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Mamba2Block(d) for _ in range(n)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok(ids)
        for b in self.blocks: x = b(x)
        return self.head(self.norm(x))


def main():
    print("Mamba-2 logits:", Mamba2(vocab=100, d=64, n=2)(torch.randint(0, 100, (2, 24))).shape)


if __name__ == "__main__":
    main()
