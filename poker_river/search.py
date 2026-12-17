"""
Monte Carlo rollout search for one river decision
For each legal action the agent samples the hidden cards, plays the rest of the river
in a copied game, and averages its river return. All candidate actions are tested on
the SAME sampled hands (common random numbers), so the comparison between actions is
less noisy. The search only sees what the agent can see (game.view_for(seat))

Two ways to sample the opponents' hidden cards:
  * 'uniform': any two unseen cards, equally likely. Past bets are ignored.
  * 'action':  rejection sampling. A sampled hand is kept only if the opponent's fixed
               rule, holding that hand, would have made exactly the river actions the
               opponent really made. Pre-river actions are not used.
"""
import time
import numpy as np
from .cards import RiverBoard
from .policies import features, fixed_river_action
from .river import RiverGame                

_BOARDS = {}
TIE_ORDER = {'check': 0, 'call': 1, 'raise': 2, 'fold': 3}
MAX_TRIES = 300   

def river_board(board):
    key = tuple(board)
    if key not in _BOARDS:
        if len(_BOARDS) > 2000:
            _BOARDS.clear()
        _BOARDS[key] = RiverBoard(board)
    return _BOARDS[key]

def sample_hidden_hands(view, seat, rng):
    """Uniformly sample 2 cards for every other alive player, without replacement,
    from the cards the agent cannot see. Bets are NOT used to weight hands."""
    seen = set(view.board) | set(view.hands[seat])
    deck = np.array([c for c in range(52) if c not in seen])
    others = [j for j in view.alive() if j != seat]
    pick = rng.choice(deck, 2 * len(others), replace=False).tolist()
    hands = [None] * view.NUM_SEATS
    hands[seat] = list(view.hands[seat])
    for k, j in enumerate(others):
        hands[j] = pick[2 * k:2 * k + 2]
    return hands

def actions_consistent(view, player, hs):
    """Replay the river from its first action. Return True if the fixed rule, for a
    player with hand strength `hs`, makes every river action that `player` really made."""
    g = RiverGame(view.board, [None] * 3, view.entry_folded, view.entry_chips, view.entry_pointer)
    for p, action in view.history:
        if p == player and fixed_river_action(g, hs) != action:
            return False
        g.step(action)
    return True

class ActionSampler:
    """Rejection sampler for one decision. Results of the consistency check are cached
    per (player, hand), because the same hand is often drawn many times."""

    def __init__(self, view, seat, rb):
        self.view, self.seat, self.rb = view, seat, rb
        seen = set(view.board) | set(view.hands[seat])
        self.deck = [c for c in range(52) if c not in seen]
        self.others = [j for j in view.alive() if j != seat]
        acted = {p for p, _ in view.history}
        # an opponent who has not acted on the river gives no information
        self.constrained = {j: j in acted for j in self.others}
        self.cache = {}
        self.tries = 0
        self.draws = 0
        self.fallbacks = 0

    def _ok(self, j, hand):
        key = (j, min(hand), max(hand))
        if key not in self.cache:
            hs = self.rb.hs[self.rb.index[(hand[0], hand[1])]]
            self.cache[key] = actions_consistent(self.view, j, hs)
        return self.cache[key]

    def sample(self, rng):
        hands = [None] * self.view.NUM_SEATS
        hands[self.seat] = list(self.view.hands[self.seat])
        used = set()
        for j in self.others:
            free = [c for c in self.deck if c not in used]
            chosen = None
            for _ in range(MAX_TRIES if self.constrained[j] else 1):
                self.tries += 1
                a, b = rng.choice(len(free), 2, replace=False)
                hand = [free[a], free[b]]
                if not self.constrained[j] or self._ok(j, hand):
                    chosen = hand
                    break
            if chosen is None:             
                self.fallbacks += 1
                chosen = hand
            self.draws += 1
            hands[j] = chosen
            used.update(chosen)
        return hands

def best_action(values, legal):
    return max(legal, key=lambda a: (round(values[a], 9), -TIE_ORDER[a]))

class RolloutAgent:
    """
    continuation='fixed' uses the fixed rules for the agent's later actions inside a
    simulation; continuation='learned' uses the greedy policy of a trained Q-table.
    sampling='uniform' or 'action' chooses how the opponents' hidden cards are sampled.
    """

    def __init__(self, budget, continuation='fixed', q_agent=None, seed=0, sampling='uniform'): 
        assert continuation in ('fixed', 'learned')
        assert sampling in ('uniform', 'action')                                              
        if continuation == 'learned':
            assert q_agent is not None
        self.budget = budget
        self.continuation = continuation
        self.q_agent = q_agent
        self.seed = seed
        self.sampling = sampling          
        # diagnostics
        self.n_sims = 0
        self.n_sims_reacting = 0
        self.decision_times = []
        self.tries = 0                    
        self.draws = 0               
        self.fallbacks = 0          
        self.last_values = None        

    def _agent_later_action(self, sim, hs):
        if self.continuation == 'fixed':
            return fixed_river_action(sim, hs)
        return self.q_agent.greedy(sim, hs)

    def act(self, game, seat, hs, seed=None):
        t0 = time.perf_counter()
        rng = np.random.RandomState(self.seed if seed is None else seed)
        view = game.view_for(seat)
        rb = river_board(view.board)
        legal = view.legal_actions()
        sampler = ActionSampler(view, seat, rb) if self.sampling == 'action' else None   
        totals = {a: 0.0 for a in legal}
        for _ in range(self.budget):
            hands = sampler.sample(rng) if sampler else sample_hidden_hands(view, seat, rng) 
            scores = {j: rb.scores[rb.index[tuple(hands[j])]] for j in view.alive()}
            hs_of = {j: rb.hs[rb.index[tuple(hands[j])]] for j in view.alive() if j != seat}
            for a in legal:
                sim = view.copy()
                sim.hands = hands
                sim.step(a)
                reacted = False
                while not sim.is_over():
                    p = sim.pointer
                    if p == seat:
                        reacted = True
                        sim.step(self._agent_later_action(sim, hs))
                    else:
                        sim.step(fixed_river_action(sim, hs_of[p]))
                totals[a] += sim.river_return(seat, scores)
                self.n_sims += 1
                self.n_sims_reacting += reacted
        if sampler:                                
            self.tries += sampler.tries
            self.draws += sampler.draws
            self.fallbacks += sampler.fallbacks
        values = {a: totals[a] / self.budget for a in legal}
        self.last_values = values                    
        self.decision_times.append(time.perf_counter() - t0)
        return best_action(values, legal)