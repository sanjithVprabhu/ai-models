"""REINFORCE / Vanilla Policy Gradient (Williams 1992).
   grad theta J = E [sum_t G_t * grad log pi_theta(a_t|s_t)]."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Corridor:
    def __init__(self, N=8): self.N = N; self.reset()
    def reset(self): self.s = self.N // 2; return self.s
    def step(self, a):
        self.s += -1 if a == 0 else 1
        self.s = max(0, min(self.N, self.s))
        return self.s, (5 if self.s == self.N else -1), self.s == self.N


class Policy(nn.Module):
    def __init__(self, n_states, n_actions):
        super().__init__()
        self.net = nn.Sequential(nn.Embedding(n_states + 1, 16), nn.Flatten(),
                                 nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, n_actions))

    def forward(self, s):                       # s: (B,)
        return F.log_softmax(self.net(s.unsqueeze(-1)), dim=-1)


def main():
    torch.manual_seed(0)
    env = Corridor()
    pi = Policy(env.N, 2)
    opt = torch.optim.Adam(pi.parameters(), lr=1e-2)
    gamma = 0.99
    for ep in range(400):
        s = env.reset(); log_probs, rewards = [], []
        for _ in range(40):
            logp = pi(torch.tensor([s]))[0]
            a = torch.distributions.Categorical(logits=logp).sample()
            log_probs.append(logp[a]); s, r, done = env.step(a.item()); rewards.append(r)
            if done: break
        # discounted returns
        G, returns = 0, []
        for r in reversed(rewards):
            G = r + gamma * G; returns.insert(0, G)
        returns = torch.tensor(returns, dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-6)
        loss = -(torch.stack(log_probs) * returns).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 40 == 0:
            print(f"ep {ep}  return={sum(rewards):.1f}")


if __name__ == "__main__":
    main()
