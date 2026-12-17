"""
A lightweight copy of RLCard's river betting round

RLCard plays the hand up to the river. From the river onward, both real play and
search simulations use RiverGame, which follows RLCard's limit Hold'em rules exactly
(see tests.py, which checks legal actions and payoffs against RLCard)

RLCard rules reproduced here:
  * river raise size = 4 chips (2 x big blind), at most 4 raises in the round;
  * 'fold' is always legal; 'check' only when not facing a bet; 'call' only when facing one;
  * the round ends when `not_raise_num` reaches the TOTAL number of seats (3), even if a
    player has folded earlier, so a 2-player river can give a player one extra decision;
  * the hand ends at once when only one player is left.
"""

ACTIONS = ['call', 'raise', 'fold', 'check']
class RiverGame:
    NUM_SEATS = 3
    RAISE_AMOUNT = 4
    ALLOWED_RAISES = 4

    def __init__(self, board, hands, folded, in_chips, pointer):
        self.board = list(board)
        self.hands = [list(h) if h is not None else None for h in hands]
        self.folded = list(folded)
        self.in_chips = list(in_chips)
        self.entry_chips = list(in_chips)
        self.entry_folded = list(folded)      
        self.entry_pointer = pointer       
        self.raised = [0] * self.NUM_SEATS
        self.have_raised = 0
        self.not_raise_num = 0
        self.pointer = pointer
        self.history = []      
        self.over = self._alive_count() <= 1

# basics
    @classmethod
    def from_snapshot(cls, snap):
        return cls(snap['board'], snap['hands'], snap['folded'], snap['in_chips'], snap['pointer'])

    def copy(self):
        g = RiverGame.__new__(RiverGame)
        g.board = self.board
        g.hands = [list(h) if h is not None else None for h in self.hands]
        g.folded = list(self.folded)
        g.in_chips = list(self.in_chips)
        g.entry_chips = self.entry_chips
        g.entry_folded = self.entry_folded    
        g.entry_pointer = self.entry_pointer  
        g.raised = list(self.raised)
        g.have_raised = self.have_raised
        g.not_raise_num = self.not_raise_num
        g.pointer = self.pointer
        g.history = list(self.history)
        g.over = self.over
        return g

    def _alive_count(self):
        return sum(1 for f in self.folded if not f)

    def alive(self):
        return [i for i in range(self.NUM_SEATS) if not self.folded[i]]

    def is_over(self):
        return self.over

    def legal_actions(self):
        acts = ['call', 'raise', 'fold', 'check']
        if self.have_raised >= self.ALLOWED_RAISES:
            acts.remove('raise')
        if self.raised[self.pointer] < max(self.raised):
            acts.remove('check')
        if self.raised[self.pointer] == max(self.raised):
            acts.remove('call')
        return acts

    def call_cost(self, seat=None):
        seat = self.pointer if seat is None else seat
        return max(self.raised) - self.raised[seat]

    def pot(self):
        return sum(self.in_chips)

    # step
    def step(self, action):
        if self.over:
            raise RuntimeError('game is over')
        if action not in self.legal_actions():
            raise ValueError(f'{action} is not legal; legal: {self.legal_actions()}')
        p = self.pointer
        self.history.append((p, action))
        if action == 'call':
            diff = max(self.raised) - self.raised[p]
            self.raised[p] = max(self.raised)
            self.in_chips[p] += diff
            self.not_raise_num += 1
        elif action == 'raise':
            diff = max(self.raised) - self.raised[p] + self.RAISE_AMOUNT
            self.raised[p] = max(self.raised) + self.RAISE_AMOUNT
            self.in_chips[p] += diff
            self.have_raised += 1
            self.not_raise_num = 1
        elif action == 'fold':
            self.folded[p] = True
        elif action == 'check':
            self.not_raise_num += 1
        nxt = (p + 1) % self.NUM_SEATS
        while self.folded[nxt]:
            nxt = (nxt + 1) % self.NUM_SEATS
        self.pointer = nxt
        if self._alive_count() == 1 or self.not_raise_num >= self.NUM_SEATS:
            self.over = True

    # results
    """
    Net chips won or lost over the WHOLE hand (same as RLCard payoff x big blind)
    `scores` maps seat -> hand score; computed from self.hands when not given
    """
    def payoffs(self, scores=None):
        alive = self.alive()
        if len(alive) == 1:
            winners = alive
        else:
            if scores is None:
                from .cards import evaluate
                scores = {i: evaluate(self.hands[i] + self.board) for i in alive}
            best = max(scores[i] for i in alive)
            winners = [i for i in alive if scores[i] == best]
        total = self.pot()
        return [(total / len(winners) if i in winners else 0.0) - self.in_chips[i]
                for i in range(self.NUM_SEATS)]


    """
    Chips received at settlement minus chips added on the river
    """
    def river_return(self, seat, scores=None):
        return self.payoffs(scores)[seat] + self.entry_chips[seat]

    # what a seat sees
    """
    A copy in which every other player's hand is hidden (None)
    """
    def view_for(self, seat):
        g = self.copy()
        g.hands = [list(h) if (i == seat and h is not None) else None
                   for i, h in enumerate(self.hands)]
        return g

    """
    Number of alive opponents who act after `seat` in the river order
    0 means `seat` is last to act, i.e. in position
    """
    def seats_to_act_after(self, seat):
        start = self.history[0][0] if self.history else self.pointer
        order = []
        s = start
        for _ in range(self.NUM_SEATS):
            if not self.folded[s] or s == seat:
                order.append(s)
            s = (s + 1) % self.NUM_SEATS
        return len(order) - 1 - order.index(seat)