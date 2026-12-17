"""
Fixed threshold strategy and the feature map used by Q-learning
"""

# Thresholds of the fixed strategy
RAISE_EQUITY = 0.70
CALL_MARGIN = 0.00 

"""
Simple rule on hand strength and call cost
hs: hand strength vs one random hand; equity vs n opponents is approximated by hs ** n
cost: chips needed to call; pot: chips already in the pot
"""
def fixed_action(hs, n_opponents, cost, pot, legal):
    equity = hs ** max(n_opponents, 1)
    if 'raise' in legal and equity >= RAISE_EQUITY:
        return 'raise'
    if cost > 0:
        pot_odds = cost / (pot + cost)
        if equity >= pot_odds + CALL_MARGIN and 'call' in legal:
            return 'call'
        return 'fold'
    return 'check'

def fixed_river_action(game, hs):
    """
    Fixed strategy for the seat to act in a RiverGame
    """
    seat = game.pointer
    n_opp = len(game.alive()) - 1
    return fixed_action(hs, n_opp, game.call_cost(seat), game.pot(), game.legal_actions())


# features
HS_BINS = [0.30, 0.50, 0.65, 0.80, 0.90]  
def hs_bin(hs):
    for i, edge in enumerate(HS_BINS):
        if hs < edge:
            return i
    return len(HS_BINS)


def features(game, hs):
    """
    Grouped features of the seat to act (only information that seat can see)
    (hand-strength group, players left (2 or 3), facing a bet (0 none / 1 cheap / 2 expensive),
     raises so far this round (0, 1, 2+), in position (1 if no opponent acts after us))
    """
    seat = game.pointer
    cost = game.call_cost(seat)
    if cost == 0:
        facing = 0
    else:
        facing = 1 if cost / (game.pot() + cost) < 0.20 else 2
    raises = min(game.have_raised, 2)
    in_pos = 1 if game.seats_to_act_after(seat) == 0 else 0
    return (hs_bin(hs), len(game.alive()), facing, raises, in_pos)
