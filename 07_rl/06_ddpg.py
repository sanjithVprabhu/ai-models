"""DDPG (Lillicrap 2015). Off-policy actor-critic for continuous actions.
   Deterministic actor mu_theta(s); critic Q_phi(s, a).
   Targets stabilize training: mu' and Q' updated via Polyak averaging."""
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque


class Pendulum1D:
    """Toy continuous env: state x in R, action u in [-1,1]. Goal: drive x to 0."""
    def __init__(self): self.reset()
    def reset(self): self.x = float(random.uniform(-2, 2)); return [self.x]
    def step(self, u):
        self.x += float(u) * 0.2
        return [self.x], -abs(self.x), abs(self.x) < 0.05


class Actor(nn.Module):
    def __init__(self, sd, ad):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sd, 32), nn.ReLU(), nn.Linear(32, ad), nn.Tanh())

    def forward(self, s): return self.net(s)


class Critic(nn.Module):
    def __init__(self, sd, ad):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sd + ad, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, s, a): return self.net(torch.cat([s, a], -1)).squeeze(-1)


def soft_update(tgt, src, tau=0.005):
    for tp, p in zip(tgt.parameters(), src.parameters()):
        tp.data.lerp_(p.data, tau)


def main():
    torch.manual_seed(0); random.seed(0)
    env = Pendulum1D()
    mu = Actor(1, 1); mu_t = Actor(1, 1); mu_t.load_state_dict(mu.state_dict())
    q = Critic(1, 1); q_t = Critic(1, 1); q_t.load_state_dict(q.state_dict())
    opt_mu = torch.optim.Adam(mu.parameters(), lr=1e-3)
    opt_q = torch.optim.Adam(q.parameters(), lr=1e-3)
    buf = deque(maxlen=5000); gamma = 0.99
    for ep in range(300):
        s = env.reset(); total = 0
        for _ in range(50):
            with torch.no_grad():
                a = mu(torch.tensor(s, dtype=torch.float32)).item() + random.gauss(0, 0.1)
                a = max(-1, min(1, a))
            s2, r, done = env.step(a); total += r
            buf.append((s, [a], r, s2, done)); s = s2
            if len(buf) >= 64:
                batch = random.sample(buf, 64)
                S = torch.tensor([b[0] for b in batch], dtype=torch.float32)
                A = torch.tensor([b[1] for b in batch], dtype=torch.float32)
                R = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                S2 = torch.tensor([b[3] for b in batch], dtype=torch.float32)
                D = torch.tensor([b[4] for b in batch], dtype=torch.float32)
                with torch.no_grad():
                    yq = R + gamma * (1 - D) * q_t(S2, mu_t(S2))
                qloss = F.mse_loss(q(S, A), yq)
                opt_q.zero_grad(); qloss.backward(); opt_q.step()
                aloss = -q(S, mu(S)).mean()
                opt_mu.zero_grad(); aloss.backward(); opt_mu.step()
                soft_update(mu_t, mu); soft_update(q_t, q)
            if done: break
        if ep % 30 == 0:
            print(f"ep {ep}  return={total:.2f}")


if __name__ == "__main__":
    main()
