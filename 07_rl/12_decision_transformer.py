"""Decision Transformer (Chen 2021). Reframe RL as sequence modeling.
   Input sequence: (R_1, s_1, a_1, R_2, s_2, a_2, ...). At inference, condition on a target
   return-to-go and let the transformer autoregressively predict actions."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DecisionTransformer(nn.Module):
    def __init__(self, state_dim, n_actions, d=64, max_steps=20):
        super().__init__()
        self.embed_R = nn.Linear(1, d)
        self.embed_s = nn.Linear(state_dim, d)
        self.embed_a = nn.Embedding(n_actions, d)
        self.pos = nn.Parameter(torch.zeros(1, 3 * max_steps, d))
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, 3)
        self.head_action = nn.Linear(d, n_actions)
        self.max_steps = max_steps

    def forward(self, R, s, a):                                # (B, T, ...) sequences
        B, T = R.shape[:2]
        eR = self.embed_R(R.unsqueeze(-1))
        eS = self.embed_s(s)
        eA = self.embed_a(a)
        # interleave (R, s, a) per step -> (B, 3T, d)
        seq = torch.stack([eR, eS, eA], dim=2).reshape(B, 3 * T, -1)
        seq = seq + self.pos[:, :3 * T]
        mask = nn.Transformer.generate_square_subsequent_mask(3 * T).to(seq.device)
        out = self.transformer(seq, mask=mask)
        # action prediction reads from position of s (offset 1 in each triple)
        s_idx = torch.arange(T) * 3 + 1
        return self.head_action(out[:, s_idx])                  # (B, T, n_actions)


def main():
    torch.manual_seed(0)
    B, T = 8, 10; sd, na = 4, 3
    R = torch.randn(B, T)
    s = torch.randn(B, T, sd)
    a = torch.randint(0, na, (B, T))
    model = DecisionTransformer(sd, na)
    logits = model(R, s, a)
    loss = F.cross_entropy(logits.reshape(-1, na), a.reshape(-1))
    print("DT logits:", logits.shape, "  toy_loss=", loss.item())


if __name__ == "__main__":
    main()
