"""Tabular Q-Learning (Watkins 1989). Off-policy TD control on a tiny gridworld.
   Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))."""
import numpy as np


class GridWorld:
    """5x5 grid. Start (0,0), goal (4,4), each step reward -1, goal +10."""
    def __init__(self, n=5):
        self.n = n
        self.goal = (n - 1, n - 1)
        self.reset()

    def reset(self):
        self.s = (0, 0); return self.s

    def step(self, a):
        i, j = self.s
        di, dj = [(-1, 0), (1, 0), (0, -1), (0, 1)][a]
        ni, nj = max(0, min(self.n - 1, i + di)), max(0, min(self.n - 1, j + dj))
        self.s = (ni, nj)
        done = self.s == self.goal
        return self.s, (10 if done else -1), done


def main():
    np.random.seed(0)
    env = GridWorld(5)
    Q = np.zeros((5, 5, 4))
    alpha, gamma, eps = 0.5, 0.95, 0.1
    for ep in range(500):
        s = env.reset()
        for _ in range(200):
            a = np.random.randint(4) if np.random.rand() < eps else int(Q[s].argmax())
            s2, r, done = env.step(a)
            Q[s][a] += alpha * (r + gamma * Q[s2].max() - Q[s][a])
            s = s2
            if done: break
    # show greedy policy
    policy = Q.argmax(-1)
    arrows = {0: "^", 1: "v", 2: "<", 3: ">"}
    for i in range(5):
        print(" ".join(arrows[a] for a in policy[i]))


if __name__ == "__main__":
    main()
