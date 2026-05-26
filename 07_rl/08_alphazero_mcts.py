"""AlphaZero-style MCTS (Silver 2017). Generic toolkit + a tiny tic-tac-toe demo.
   - PUCT selection: a = argmax_a Q(s,a) + c * P(s,a) * sqrt(sum_b N(s,b)) / (1 + N(s,a))
   - Expand a leaf: ask the network for (pi_prior, value)
   - Backup the value along the path."""
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TicTacToe:
    def __init__(self): self.board = [0] * 9; self.turn = 1
    def clone(self):
        c = TicTacToe(); c.board = self.board.copy(); c.turn = self.turn; return c
    def legal(self): return [i for i, v in enumerate(self.board) if v == 0]
    def play(self, a):
        self.board[a] = self.turn; self.turn *= -1
    def winner(self):
        L = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
        for a,b,c in L:
            if self.board[a] != 0 and self.board[a] == self.board[b] == self.board[c]:
                return self.board[a]
        if 0 not in self.board: return 0
        return None
    def state(self):
        return np.array([self.board, [int(b == self.turn) for b in self.board],
                         [int(b == -self.turn) for b in self.board]], dtype=np.float32)


class AZNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(27, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.pi_head = nn.Linear(64, 9)
        self.v_head = nn.Linear(64, 1)

    def forward(self, s):
        h = self.body(s)
        return F.softmax(self.pi_head(h), -1), torch.tanh(self.v_head(h))


class Node:
    def __init__(self, prior=0.0):
        self.N = 0; self.W = 0.0; self.P = prior
        self.children = {}

    @property
    def Q(self): return self.W / (self.N + 1e-8)


def mcts(root_state, net, n_sim=50, c=1.5):
    root = Node(1.0)
    s = torch.tensor(root_state.state()).unsqueeze(0)
    pi, _ = net(s)
    for a in root_state.legal():
        root.children[a] = Node(prior=pi[0, a].item())
    for _ in range(n_sim):
        node = root; path = [node]; state = root_state.clone()
        # select
        while node.children:
            a, node = max(node.children.items(),
                          key=lambda kv: kv[1].Q + c * kv[1].P * math.sqrt(sum(ch.N for ch in node.children.values()) + 1) / (1 + kv[1].N))
            state.play(a); path.append(node)
        # expand
        w = state.winner()
        if w is None:
            s = torch.tensor(state.state()).unsqueeze(0)
            with torch.no_grad():
                pi, v = net(s)
            for a in state.legal():
                node.children[a] = Node(prior=pi[0, a].item())
            value = v.item()
        else:
            value = w * state.turn   # from the perspective of the player to move
        # backup
        for n in reversed(path):
            n.N += 1; n.W += value; value = -value
    visits = np.zeros(9)
    for a, ch in root.children.items(): visits[a] = ch.N
    return visits / visits.sum()


def main():
    net = AZNet()
    game = TicTacToe()
    while game.winner() is None:
        pi = mcts(game, net, n_sim=80)
        a = int(np.argmax(pi))
        print(f"player {'X' if game.turn == 1 else 'O'} -> {a},  visits={pi.round(2)}")
        game.play(a)
    print("winner:", game.winner(), " board:", game.board)


if __name__ == "__main__":
    main()
