"""Neural ODE (Chen 2018). A continuous-depth neural net: dh/dt = f_theta(h(t), t).
   Forward = ODE solve from t0 to t1. Adjoint method gives constant-memory backprop.
   Here we use simple Euler/RK4 (autograd handles gradients) for clarity."""
import torch
import torch.nn as nn


class ODEFunc(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 1, 32), nn.Tanh(), nn.Linear(32, d))

    def forward(self, t, h):
        return self.net(torch.cat([h, torch.full_like(h[..., :1], t)], -1))


def rk4_step(f, t, h, dt):
    k1 = f(t, h)
    k2 = f(t + dt / 2, h + dt / 2 * k1)
    k3 = f(t + dt / 2, h + dt / 2 * k2)
    k4 = f(t + dt, h + dt * k3)
    return h + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def odeint(f, h0, t_span, n_steps=20):
    t0, t1 = t_span
    dt = (t1 - t0) / n_steps
    h = h0
    t = t0
    for _ in range(n_steps):
        h = rk4_step(f, t, h, dt)
        t += dt
    return h


class NeuralODE(nn.Module):
    def __init__(self, in_dim, n_classes):
        super().__init__()
        self.f = ODEFunc(in_dim)
        self.head = nn.Linear(in_dim, n_classes)

    def forward(self, x):
        h = odeint(self.f, x, (0.0, 1.0))
        return self.head(h)


def main():
    torch.manual_seed(0)
    X = torch.randn(64, 4); y = (X.sum(-1) > 0).long()
    m = NeuralODE(4, 2)
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    for ep in range(100):
        logits = m(X); loss = nn.functional.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 20 == 0:
            print(f"ep {ep}  loss={loss.item():.4f}  acc={(logits.argmax(-1) == y).float().mean().item():.2f}")


if __name__ == "__main__":
    main()
