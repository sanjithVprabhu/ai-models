"""Mamba (Gu & Dao 2023). Selective State Space Model (S6).
   A linear recurrent state h_t = A_bar h_{t-1} + B_bar x_t,  y_t = C h_t + D x_t.
   Key innovation over S4: A_bar, B_bar, C are *input-dependent* (selective).
   This file uses the readable sequential form; the official impl is a fused CUDA kernel
   that runs in parallel with O(T) memory."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveSSM(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        d_inner = expand * d_model
        self.d_inner = d_inner
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, padding=d_conv - 1)
        # x_proj produces (delta_proj, B, C) projections per token
        self.x_proj = nn.Linear(d_inner, d_state * 2 + d_state, bias=False)  # B (d_state), C (d_state), delta (d_state)
        # but in Mamba: dt_proj produces delta (d_inner)
        self.dt_proj = nn.Linear(d_state, d_inner, bias=True)
        # A: (d_inner, d_state).  Learn log(-A) to ensure A < 0.
        A = torch.arange(1, d_state + 1).float().repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x):                                   # (B, T, D)
        B, T, _ = x.shape
        xz = self.in_proj(x).chunk(2, dim=-1)
        x_in, z = xz                                        # x_in: (B, T, d_inner)
        x_conv = self.conv1d(x_in.transpose(1, 2))[..., :T].transpose(1, 2)
        x_act = F.silu(x_conv)
        # input-dependent params
        x_db = self.x_proj(x_act)                           # (B, T, 3*d_state)
        delta_pre, B_t, C_t = torch.split(x_db, [self.d_state, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(delta_pre))          # (B, T, d_inner)
        A = -torch.exp(self.A_log)                           # (d_inner, d_state)
        # discretize:  A_bar = exp(delta * A);  B_bar = delta * B
        # we expand: deltaA: (B, T, d_inner, d_state)
        deltaA = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        deltaB = delta.unsqueeze(-1) * B_t.unsqueeze(2)      # (B, T, d_inner, d_state)
        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device)
        ys = []
        for t in range(T):
            h = deltaA[:, t] * h + deltaB[:, t] * x_act[:, t].unsqueeze(-1)
            # y_t = sum_n C_t,n * h_n
            y_t = (h * C_t[:, t].unsqueeze(1)).sum(-1)       # (B, d_inner)
            ys.append(y_t)
        y = torch.stack(ys, dim=1) + self.D * x_act          # (B, T, d_inner)
        y = y * F.silu(z)
        return self.out_proj(y)


class MambaBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ssm = SelectiveSSM(d)

    def forward(self, x):
        return x + self.ssm(self.norm(x))


class Mamba(nn.Module):
    def __init__(self, vocab, d=128, n=4):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([MambaBlock(d) for _ in range(n)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok(ids)
        for b in self.blocks: x = b(x)
        return self.head(self.norm(x))


def main():
    print("Mamba logits:", Mamba(vocab=100, d=64, n=2)(torch.randint(0, 100, (2, 24))).shape)


if __name__ == "__main__":
    main()
