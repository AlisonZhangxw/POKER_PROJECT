from itertools import combinations
import numpy as np

"""
Card encoding, a fast 7-card hand evaluator, and hand-strength estimates
Cards are integers 0..51: 
card = rank * 4 + suit, rank 0..12 means 2..A
RLCard writes cards as strings such as 'SA' - suit letter, then rank letter
"""

RANK_CHARS = '23456789TJQKA'
SUIT_CHARS = 'SHDC'
# 'SA' -> integer card
def from_rlcard(index):
    return RANK_CHARS.index(index[1]) * 4 + SUIT_CHARS.index(index[0])
# integer card -> 'SA'
def to_rlcard(card):
    return SUIT_CHARS[card % 4] + RANK_CHARS[card // 4]

# evaluator
# Straight masks: highest straight first. The wheel (A-2-3-4-5) is last
_STRAIGHTS = [(sum(1 << (h - i) for i in range(5)), h) for h in range(12, 3, -1)]
_STRAIGHTS.append(((1 << 12) | 0b1111, 3))

def _straight_high(mask):
    for m, high in _STRAIGHTS:
        if mask & m == m:
            return high
    return -1

def _encode(category, kickers):
    value = category
    for i in range(5):
        value = value * 16 + (kickers[i] if i < len(kickers) else 0)
    return value

"""
Return an integer score for the best 5-card hand in `cards` (5-7 cards)
A larger score is a stronger hand; equal scores tie
Categories: 
8 straight flush, 7 quads, 6 full house, 5 flush, 4 straight, 3 trips, 2 two pair, 1 pair, 0 high card
"""
def evaluate(cards):
    counts = [0] * 13
    suits = [0] * 4
    for c in cards:
        counts[c >> 2] += 1
        suits[c & 3] += 1

    flush_suit = -1
    for s in range(4):
        if suits[s] >= 5:
            flush_suit = s
    if flush_suit >= 0:
        fmask = 0
        for c in cards:
            if c & 3 == flush_suit:
                fmask |= 1 << (c >> 2)
        high = _straight_high(fmask)
        if high >= 0:
            return _encode(8, [high])

    quads, trips, pairs, singles = [], [], [], []
    for r in range(12, -1, -1):
        n = counts[r]
        if n == 4:
            quads.append(r)
        elif n == 3:
            trips.append(r)
        elif n == 2:
            pairs.append(r)
        elif n == 1:
            singles.append(r)

    if quads:
        q = quads[0]
        kick = max([r for r in range(13) if counts[r] and r != q])
        return _encode(7, [q, kick])
    if trips and (len(trips) >= 2 or pairs):
        t = trips[0]
        p = max(trips[1:] + pairs)
        return _encode(6, [t, p])
    if flush_suit >= 0:
        ranks = sorted((c >> 2 for c in cards if c & 3 == flush_suit), reverse=True)
        return _encode(5, ranks[:5])
    mask = 0
    for r in range(13):
        if counts[r]:
            mask |= 1 << r
    high = _straight_high(mask)
    if high >= 0:
        return _encode(4, [high])
    if trips:
        t = trips[0]
        kick = [r for r in range(12, -1, -1) if counts[r] and r != t][:2]
        return _encode(3, [t] + kick)
    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        kick = [r for r in range(12, -1, -1) if counts[r] and r not in (p1, p2)][:1]
        return _encode(2, [p1, p2] + kick)
    if pairs:
        p = pairs[0]
        kick = [r for r in range(12, -1, -1) if counts[r] and r != p][:3]
        return _encode(1, [p] + kick)
    return _encode(0, singles[:5])


# hand strength
"""
Exact hand strength of every possible 2-card hand on a fixed 5-card board
Hand strength (HS) of a hand = probability that it beats one uniformly random
opponent hand (ties count half), using only cards not on the board and not in the hand
One table is built per board; looking up any hand is then O(1)
"""
class RiverBoard:
    def __init__(self, board):
        self.board = list(board)
        rest = [c for c in range(52) if c not in self.board]
        self.combos = list(combinations(rest, 2))
        self.index = {}
        for i, (a, b) in enumerate(self.combos):
            self.index[(a, b)] = i
            self.index[(b, a)] = i
        scores = np.array([evaluate(self.board + [a, b]) for a, b in self.combos])
        member = np.zeros((len(self.combos), 52), dtype=np.int32)
        for i, (a, b) in enumerate(self.combos):
            member[i, a] = 1
            member[i, b] = 1
        compatible = (member @ member.T) == 0
        less = scores[:, None] > scores[None, :]
        equal = scores[:, None] == scores[None, :]
        wins = (less & compatible).sum(axis=1)
        ties = (equal & compatible).sum(axis=1)
        self.hs = (wins + 0.5 * ties) / compatible.sum(axis=1)
        self.scores = scores

    def strength(self, hand):
        return float(self.hs[self.index[(hand[0], hand[1])]])

_PREFLOP_CACHE = {}

def _preflop_key(hand):
    r1, r2 = sorted((hand[0] >> 2, hand[1] >> 2), reverse=True)
    suited = (hand[0] & 3) == (hand[1] & 3)
    return r1, r2, suited

"""
Monte Carlo hand strength before the river: 
sample the rest of the board and one random opponent hand, and count wins (ties count half)
"""
def strength_mc(hand, board, rng, samples=40):
    used = set(hand) | set(board)
    deck = np.array([c for c in range(52) if c not in used])
    need = 5 - len(board) + 2
    total = 0.0
    for _ in range(samples):
        pick = rng.choice(deck, need, replace=False).tolist()
        full_board = list(board) + pick[2:]
        mine = evaluate(list(hand) + full_board)
        theirs = evaluate(pick[:2] + full_board)
        total += 1.0 if mine > theirs else (0.5 if mine == theirs else 0.0)
    return total / samples

# Preflop hand strength, cached by hand class
def preflop_strength(hand):
    key = _preflop_key(hand)
    if key not in _PREFLOP_CACHE:
        # Use one fixed representative hand per class, so the value never depends on which hand of the class happened to be seen first.
        r1, r2, suited = key
        rep = [r1 * 4, r2 * 4] if suited else [r1 * 4, r2 * 4 + 1]
        rng = np.random.RandomState(1000 + r1 * 100 + r2 * 2 + suited)
        _PREFLOP_CACHE[key] = strength_mc(rep, [], rng, samples=400)
    return _PREFLOP_CACHE[key]
