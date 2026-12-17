"""
Play hands with RLCard up to the river and save river-entry snapshots
Every seat uses the same fixed strategy before the river, so a snapshot does not
depend on which method is being tested. Each hand uses its own seed: the same seed
always gives the same cards and the same pre-river actions (matched test seeds)
"""
import copy
import numpy as np
from rlcard.games.limitholdem.game import LimitHoldemGame
from rlcard.games.limitholdem.player import PlayerStatus
from .cards import RiverBoard, from_rlcard, preflop_strength, strength_mc
from .policies import fixed_action

def _alive(game):
    return [i for i, p in enumerate(game.players) if p.status == PlayerStatus.ALIVE]

def play_to_river(seed, mc_samples=40, keep_game=False):
    """
    Play one hand to the river. Returns a snapshot dict, or None if the hand ended before the river
    """
    game = LimitHoldemGame(num_players=3)
    game.np_random = np.random.RandomState(seed)
    game.init_game()
    rng = np.random.RandomState(seed + 7_000_000)
    hs_cache = {}
    while not game.is_over() and game.round_counter < 3:
        seat = game.game_pointer
        hand = [from_rlcard(c.get_index()) for c in game.players[seat].hand]
        board = [from_rlcard(c.get_index()) for c in game.public_cards]
        key = (seat, len(board))
        if key not in hs_cache:
            hs_cache[key] = preflop_strength(hand) if not board else strength_mc(hand, board, rng, mc_samples)
        rnd = game.round
        cost = max(rnd.raised) - rnd.raised[seat]
        pot = sum(p.in_chips for p in game.players)
        action = fixed_action(hs_cache[key], 1, cost, pot, game.get_legal_actions())
        game.step(action)
    if game.is_over():
        return None
    snap = {
        'seed': seed,
        'board': [from_rlcard(c.get_index()) for c in game.public_cards],
        'hands': [[from_rlcard(c.get_index()) for c in p.hand] for p in game.players],
        'folded': [p.status != PlayerStatus.ALIVE for p in game.players],
        'in_chips': [p.in_chips for p in game.players],
        'pointer': game.game_pointer,
    }
    rb = RiverBoard(snap['board'])
    snap['hs'] = [rb.strength(h) for h in snap['hands']]
    if keep_game:
        snap['rlcard_game'] = copy.deepcopy(game)
    return snap


def make_snapshots(seed_start, n_hands):
    """Snapshots for hands with seeds seed_start .. seed_start + n_hands - 1."""
    out = []
    for s in range(seed_start, seed_start + n_hands):
        snap = play_to_river(s)
        if snap is not None:
            out.append(snap)
    return out
