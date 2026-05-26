"""DQN (Mnih 2013/2015). Q-learning with a neural network function approximator,
   experience replay buffer, and a target network. Demonstrated on a toy 1-D corridor."""
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque


class Corridor:
    """States 0..N. Start in the middle. Actions 0=left, 1=right. Goal at state N. Reward -1 per step, +10 at goal."""
    def __init__(self, N=10): self.N = N; self.reset()
    def reset(self): self.s = self.N // 2; return self.s
    def step(self, a):
        self.s += -1 if a == 0 else 1
        self.s = max(0, min(self.N, self.s))
        return self.s, (10 if self.s == self.N else -1), self.s == self.N


class QNet(nn.Module):
    def __init__(self, n_states, n_actions):
        super().__init__()
        self.emb = nn.Embedding(n_states + 1, 16)
        self.net = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, n_actions))

    def forward(self, s):
        return self.net(self.emb(s))


def main():
    torch.manual_seed(0); random.seed(0)
    env = Corridor(10)
    q = QNet(env.N, 2); target = QNet(env.N, 2); target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=1e-3)
    buf = deque(maxlen=5000)
    gamma, eps = 0.95, 1.0
    for ep in range(300):
        s = env.reset(); total = 0
        for _ in range(50):
            if random.random() < eps:
                a = random.randint(0, 1)
            else:
                with torch.no_grad():
                    a = int(q(torch.tensor([s])).argmax().item())
            s2, r, done = env.step(a); total += r
            buf.append((s, a, r, s2, done))
            if len(buf) >= 64:
                batch = random.sample(buf, 64)
                S = torch.tensor([b[0] for b in batch])
                A = torch.tensor([b[1] for b in batch])
                R = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                S2 = torch.tensor([b[3] for b in batch])
                D = torch.tensor([b[4] for b in batch], dtype=torch.float32)
                q_pred = q(S).gather(1, A.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    q_tgt = R + gamma * target(S2).max(1).values * (1 - D)
                loss = F.mse_loss(q_pred, q_tgt)
                opt.zero_grad(); loss.backward(); opt.step()
            s = s2
            if done: break
        eps = max(0.05, eps * 0.97)
        if ep % 20 == 0:
            target.load_state_dict(q.state_dict())
            print(f"ep {ep}  return={total}  eps={eps:.2f}")


if __name__ == "__main__":
    main()
