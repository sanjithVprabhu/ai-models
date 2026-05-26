"""PPO (Schulman 2017). Clipped surrogate objective:
   r_t(theta) = pi_theta(a|s) / pi_old(a|s)
   L^CLIP = E[ min(r_t A_t, clip(r_t, 1-eps, 1+eps) A_t) ]"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Corridor:
    def __init__(self, N=10): self.N = N; self.reset()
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
        return self.pi(h), self.v(h).squeeze(-1)


def gae(rewards, values, gamma=0.99, lam=0.95):
    adv = []
    g = 0
    values = values + [0.0]
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        g = delta + gamma * lam * g
        adv.insert(0, g)
    return adv


def main():
    torch.manual_seed(0)
    env = Corridor()
    ac = ActorCritic(env.N, 2)
    opt = torch.optim.Adam(ac.parameters(), lr=3e-3)
    EPS = 0.2
    for ep in range(300):
        # collect rollout
        S, A, LOGP, R, V = [], [], [], [], []
        s = env.reset()
        for _ in range(50):
            with torch.no_grad():
                logits, v = ac(torch.tensor([s]))
                dist = torch.distributions.Categorical(logits=logits[0])
                a = dist.sample()
            S.append(s); A.append(a.item()); LOGP.append(dist.log_prob(a).item()); V.append(v.item())
            s, r, done = env.step(a.item()); R.append(r)
            if done: break
        adv = gae(R, V); ret = [a + v for a, v in zip(adv, V)]
        S = torch.tensor(S); A = torch.tensor(A); OLD = torch.tensor(LOGP)
        ADV = torch.tensor(adv, dtype=torch.float32); RET = torch.tensor(ret, dtype=torch.float32)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-6)
        for _ in range(4):
            logits, vals = ac(S)
            dist = torch.distributions.Categorical(logits=logits)
            new_lp = dist.log_prob(A)
            ratio = (new_lp - OLD).exp()
            surr1 = ratio * ADV
            surr2 = torch.clamp(ratio, 1 - EPS, 1 + EPS) * ADV
            policy_loss = -torch.min(surr1, surr2).mean()
            v_loss = F.mse_loss(vals, RET)
            ent = dist.entropy().mean()
            loss = policy_loss + 0.5 * v_loss - 0.01 * ent
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % 30 == 0:
            print(f"ep {ep}  return={sum(R)}  ploss={policy_loss.item():.3f}")


if __name__ == "__main__":
    main()
