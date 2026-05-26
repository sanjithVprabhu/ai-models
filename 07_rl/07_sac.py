"""Soft Actor-Critic (Haarnoja 2018). Off-policy, max-entropy RL.
   Objective: maximize E[sum_t r_t + alpha * H(pi(.|s_t))]
   Twin Q-networks (take min for target); stochastic Gaussian policy; auto-tuned alpha."""
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque


class Pendulum1D:
    def __init__(self): self.reset()
    def reset(self): self.x = float(random.uniform(-2, 2)); return [self.x]
    def step(self, u):
        self.x += float(u) * 0.2
        return [self.x], -abs(self.x), abs(self.x) < 0.05


class GaussianPolicy(nn.Module):
    def __init__(self, sd, ad):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sd, 32), nn.ReLU())
        self.mean = nn.Linear(32, ad); self.log_std = nn.Linear(32, ad)

    def forward(self, s):
        h = self.net(s)
        mu = self.mean(h); log_std = self.log_std(h).clamp(-5, 2)
        std = log_std.exp()
        eps = torch.randn_like(mu)
        u = mu + std * eps                                       # reparam
        a = torch.tanh(u)                                        # squash to [-1,1]
        # change-of-variable correction
        logp = (-0.5 * ((u - mu) / std).pow(2) - log_std - 0.5 * float(torch.log(torch.tensor(2 * 3.14159))))
        logp = logp - torch.log(1 - a.pow(2) + 1e-6)
        return a, logp.sum(-1)


class Critic(nn.Module):
    def __init__(self, sd, ad):
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(sd + ad, 32), nn.ReLU(), nn.Linear(32, 1))
        self.q2 = nn.Sequential(nn.Linear(sd + ad, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, s, a):
        sa = torch.cat([s, a], -1)
        return self.q1(sa).squeeze(-1), self.q2(sa).squeeze(-1)


def soft_update(tgt, src, tau=0.005):
    for tp, p in zip(tgt.parameters(), src.parameters()):
        tp.data.lerp_(p.data, tau)


def main():
    torch.manual_seed(0); random.seed(0)
    env = Pendulum1D()
    pi = GaussianPolicy(1, 1)
    q = Critic(1, 1); q_t = Critic(1, 1); q_t.load_state_dict(q.state_dict())
    log_alpha = torch.zeros(1, requires_grad=True)
    opt_pi = torch.optim.Adam(pi.parameters(), lr=1e-3)
    opt_q = torch.optim.Adam(q.parameters(), lr=1e-3)
    opt_a = torch.optim.Adam([log_alpha], lr=1e-3)
    target_ent = -1.0; gamma = 0.99
    buf = deque(maxlen=5000)
    for ep in range(200):
        s = env.reset(); total = 0
        for _ in range(50):
            with torch.no_grad():
                a, _ = pi(torch.tensor(s, dtype=torch.float32))
            s2, r, done = env.step(a.item()); total += r
            buf.append((s, [a.item()], r, s2, done)); s = s2
            if len(buf) >= 64:
                B = random.sample(buf, 64)
                S = torch.tensor([b[0] for b in B], dtype=torch.float32)
                A = torch.tensor([b[1] for b in B], dtype=torch.float32)
                R = torch.tensor([b[2] for b in B], dtype=torch.float32)
                S2 = torch.tensor([b[3] for b in B], dtype=torch.float32)
                D = torch.tensor([b[4] for b in B], dtype=torch.float32)
                alpha = log_alpha.exp().detach()
                with torch.no_grad():
                    a2, lp2 = pi(S2)
                    q1t, q2t = q_t(S2, a2)
                    y = R + gamma * (1 - D) * (torch.min(q1t, q2t) - alpha * lp2)
                q1, q2 = q(S, A)
                qloss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
                opt_q.zero_grad(); qloss.backward(); opt_q.step()
                a_pi, lp_pi = pi(S)
                q1p, q2p = q(S, a_pi)
                p_loss = (alpha * lp_pi - torch.min(q1p, q2p)).mean()
                opt_pi.zero_grad(); p_loss.backward(); opt_pi.step()
                a_loss = -(log_alpha * (lp_pi.detach() + target_ent)).mean()
                opt_a.zero_grad(); a_loss.backward(); opt_a.step()
                soft_update(q_t, q)
            if done: break
        if ep % 25 == 0:
            print(f"ep {ep}  return={total:.2f}  alpha={log_alpha.exp().item():.3f}")


if __name__ == "__main__":
    main()
