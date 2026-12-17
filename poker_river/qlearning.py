"""
Tabular Q-learning for river decisions
Episode = the river betting round, seen from one seat (the agent)
The two other seats use the fixed strategy and are part of the environment. Reward is 0 until the end;
the final reward is the agent's river return (chips received at settlement minus chips
added on the river). No discounting (gamma = 1) because the episode is very short
"""
import pickle
from collections import defaultdict
import numpy as np
from .policies import features, fixed_river_action
from .river import ACTIONS, RiverGame
from .search import TIE_ORDER

A_INDEX = {a: i for i, a in enumerate(ACTIONS)}

class QAgent:
    def __init__(self, alpha_min=0.02, epsilon=0.1, seed=0):
        self.q = defaultdict(lambda: np.zeros(len(ACTIONS)))
        self.n = defaultdict(lambda: np.zeros(len(ACTIONS)))
        self.alpha_min = alpha_min
        self.epsilon = epsilon
        self.rng = np.random.RandomState(seed)

    # policies
    def best_legal(self, state, legal):
        qs = self.q[state] if state in self.q else np.zeros(len(ACTIONS))
        return max(legal, key=lambda a: (round(qs[A_INDEX[a]], 9), -TIE_ORDER[a]))

    def greedy(self, game, hs):
        return self.best_legal(features(game, hs), game.legal_actions())

    def max_q(self, state, legal):
        qs = self.q[state] if state in self.q else np.zeros(len(ACTIONS))
        return max(qs[A_INDEX[a]] for a in legal)

    # learning
    def _update(self, state, action, target):
        i = A_INDEX[action]
        self.n[state][i] += 1
        alpha = max(1.0 / self.n[state][i], self.alpha_min)
        self.q[state][i] += alpha * (target - self.q[state][i])

    def train_episode(self, snap, seat):
        """Play one river with epsilon-greedy exploration and Q-learning updates."""
        game = RiverGame.from_snapshot(snap)
        hs = snap['hs']
        prev = None    
        while not game.is_over():
            p = game.pointer
            if p != seat:
                game.step(fixed_river_action(game, hs[p]))
                continue
            state = features(game, hs[seat])
            legal = game.legal_actions()
            if prev is not None:     
                self._update(prev[0], prev[1], self.max_q(state, legal))
            if self.rng.rand() < self.epsilon:
                action = legal[self.rng.randint(len(legal))]
            else:
                action = self.best_legal(state, legal)
            game.step(action)
            prev = (state, action)
        reward = game.river_return(seat)
        if prev is not None:
            self._update(prev[0], prev[1], reward)
        return reward

    # save/load
    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump({'q': dict(self.q), 'n': dict(self.n)}, f)

    @classmethod
    def load(cls, path):
        agent = cls()
        with open(path, 'rb') as f:
            data = pickle.load(f)
        agent.q.update(data['q'])
        agent.n.update(data['n'])
        return agent
