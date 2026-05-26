"""Advantage Actor-Critic (Mnih 2016). Actor pi_theta(a|s), critic V_phi(s).
   Advantage A_t = G_t - V(s_t).  Actor loss = -log pi * A.detach().  Critic loss = (G - V)^2."""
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


class ActorCritic(nn.Module):
    def __init__(self, n_states, n_actions):
        super().__init__()
        self.emb = nn.Embedding(n_states + 1, 16)
        self.body = nn.Sequential(nn.Linear(16, 32), nn.ReLU())
        self.pi = nn.Linear(32, n_actions)
        self.v = nn.Linear(32, 1)

    def forward(self, s):
        h = self.body(self.emb(s))
        return F.log_softmax(self.pi(h), -1), self.v(h).squeeze(-1)


def main():
    torch.manual_seed(0)
    env = Corridor()
    ac = ActorCritic(env.N, 2)
    opt = torch.optim.Adam(ac.parameters(), lr=1e-2)
    gamma = 0.99
    for ep in range(400):
        s = env.reset(); log_probs, vals, rewards = [], [], []
        for _ in range(40):
            logp, v = ac(torch.tensor([s]))
            a = torch.distributions.Categorical(logits=logp[0]).sample()
            log_probs.append(logp[0, a]); vals.append(v[0])
            s, r, done = env.step(a.item()); rewards.append(r)
            if done: break
        G = 0; returns = []
        for r in reversed(rewards):
            G = r + gamma * G; returns.insert(0, G)
        returns = torch.tensor(returns, dtype=torch.float32)
        vals = torch.stack(vals); log_probs = torch.stack(log_probs)
        adv = returns - vals.detach()
        actor_loss = -(log_probs * adv).sum()
        critic_loss = F.mse_loss(vals, returns)
        loss = actor_loss + 0.5 * critic_loss
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 40 == 0:
            print(f"ep {ep}  return={sum(rewards):.1f}  V0={vals.mean().item():.2f}")


if __name__ == "__main__":
    main()
