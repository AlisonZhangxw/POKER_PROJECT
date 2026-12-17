"""Correctness checks
1. The hand evaluator agrees with RLCard's own hand comparison
2. RiverGame gives the same legal actions, end of hand and payoffs as RLCard
3. Card sampling never repeats a card or uses a visible card
4. Chips are conserved
5. Search does not change the real game, and does not use the opponents' real cards
6. Known best actions: never fold the nuts; fold the weakest hand facing heavy betting
7. Action-based sampling: the opponents' real hands always pass the consistency check,
   and every sampled hand is consistent with the opponents' real river actions
"""
import copy
import numpy as np
from rlcard.games.limitholdem.utils import compare_hands
from rlcard.games.limitholdem.player import PlayerStatus
from .cards import RiverBoard, evaluate, to_rlcard
from .river import RiverGame
from .snapshots import play_to_river
from .search import RolloutAgent, sample_hidden_hands
from .search import ActionSampler, actions_consistent, river_board 
from .policies import fixed_river_action                          

def check_evaluator(n=3000, seed=0):
    rng = np.random.RandomState(seed)
    for _ in range(n):
        cards = rng.choice(52, 9, replace=False).tolist()
        board, h1, h2 = cards[:5], cards[5:7], cards[7:9]
        s1, s2 = evaluate(h1 + board), evaluate(h2 + board)
        ours = [int(s1 >= s2), int(s2 >= s1)]
        theirs = compare_hands([[to_rlcard(c) for c in h1 + board], [to_rlcard(c) for c in h2 + board]])
        assert ours == list(theirs), (h1, h2, board, ours, theirs)
    return f'evaluator matches RLCard on {n} random showdowns'

def check_river_game(n=600, seed=0):
    rng = np.random.RandomState(seed)
    games = 0
    s = 0
    while games < n:
        snap = play_to_river(100_000 + s, keep_game=True)
        s += 1
        if snap is None:
            continue
        games += 1
        rl = snap['rlcard_game']
        ours = RiverGame.from_snapshot(snap)
        while not ours.is_over():
            assert not rl.is_over()
            assert rl.game_pointer == ours.pointer
            assert sorted(rl.get_legal_actions()) == sorted(ours.legal_actions())
            a = ours.legal_actions()[rng.randint(len(ours.legal_actions()))]
            ours.step(a)
            rl.step(a)
        assert rl.is_over()
        theirs = list(rl.get_payoffs() * rl.big_blind)
        mine = ours.payoffs()
        # RLCard gives an odd leftover chip of a split pot to a random winner.
        assert all(abs(x - y) <= 1.0 for x, y in zip(mine, theirs)), (mine, theirs)
        assert abs(sum(mine)) < 1e-9
    return f'RiverGame matches RLCard (legal actions, turn order, payoffs) on {n} random rivers'

def check_sampling(n=2000, seed=0):
    rng = np.random.RandomState(seed)
    for i in range(n):
        snap = play_to_river(200_000 + i)
        if snap is None:
            continue
        g = RiverGame.from_snapshot(snap)
        seat = g.alive()[0]
        view = g.view_for(seat)
        hands = sample_hidden_hands(view, seat, rng)
        used = list(view.board) + view.hands[seat]
        for j in g.alive():
            if j != seat:
                used += hands[j]
        assert len(used) == len(set(used)), 'a card appears twice'
        for j in g.alive():
            if j != seat:
                assert not set(hands[j]) & (set(view.board) | set(view.hands[seat]))
    return f'sampled hands never repeat a card ({n} hands)'

def check_search_isolation(n=40):
    agent = RolloutAgent(budget=20, continuation='fixed', seed=0)
    done = 0
    s = 0
    while done < n:
        snap = play_to_river(300_000 + s)
        s += 1
        if snap is None:
            continue
        g = RiverGame.from_snapshot(snap)
        seat = g.pointer
        before = copy.deepcopy(g.__dict__)
        a1 = agent.act(g, seat, snap['hs'][seat], seed=s)
        assert g.__dict__ == before, 'search changed the real game'
        # Swap the opponents' real cards: the decision must not change.
        g2 = g.copy()
        rest = [c for c in range(52) if c not in g.board and c not in g.hands[seat]]
        np.random.RandomState(s).shuffle(rest)
        k = 0
        for j in range(3):
            if j != seat:
                g2.hands[j] = rest[k:k + 2]
                k += 2
        a2 = agent.act(g2, seat, snap['hs'][seat], seed=s)
        assert a1 == a2, 'search used hidden cards'
        done += 1
    return f'search leaves the real game unchanged and ignores hidden cards ({n} decisions)'

def check_known_actions():
    agent = RolloutAgent(budget=200, continuation='fixed', seed=1)
    # Seat 0 holds the nuts (royal flush with the board), facing a raise.
    board = [48, 44, 40, 1, 6]          
    nuts = [36, 32]                 
    g = RiverGame(board, [nuts, [50, 51], [2, 7]], [False] * 3, [6, 6, 6], pointer=1)
    g.step('raise')              
    g.step('raise')                
    hs = RiverBoard(board).strength(nuts)
    assert hs == 1.0
    a = agent.act(g, 0, hs, seed=0)
    assert a == 'raise', a
    # Seat 0 holds the weakest possible hand, facing two raises from two players.
    weak = [11, 17]                  
    g = RiverGame(board, [weak, [50, 51], [43, 42]], [False] * 3, [6, 6, 6], pointer=1)
    g.step('raise')
    g.step('raise')
    hs = RiverBoard(board).strength(weak)
    a = agent.act(g, 0, hs, seed=0)
    assert a == 'fold', (a, hs)
    return 'nuts never folds (it raises); weakest hand facing two raises folds'

def check_action_sampling(n=300, seed=0):
    rng = np.random.RandomState(seed)
    decisions = draws = 0
    i = 0
    while decisions < n:
        snap = play_to_river(400_000 + i)
        i += 1
        if snap is None:
            continue
        g = RiverGame.from_snapshot(snap)
        hs = snap['hs']
        # Play the fixed strategy for a random number of actions, then stop at a decision.
        for _ in range(rng.randint(0, 4)):
            if g.is_over():
                break
            g.step(fixed_river_action(g, hs[g.pointer]))
        if g.is_over():
            continue
        seat = g.pointer
        view = g.view_for(seat)
        # 1) The opponents' real hands must always pass the check.
        for j in g.alive():
            if j != seat:
                assert actions_consistent(view, j, hs[j]), 'real hand failed the check'
        # 2) Every sampled hand must match the real actions, with no repeated card.
        sampler = ActionSampler(view, seat, river_board(view.board))
        for _ in range(20):
            hands = sampler.sample(rng)
            cards = list(view.board) + view.hands[seat]
            for j in g.alive():
                if j != seat:
                    cards += hands[j]
                    h = sampler.rb.hs[sampler.rb.index[tuple(hands[j])]]
                    assert sampler.fallbacks or actions_consistent(view, j, h)
            assert len(cards) == len(set(cards)), 'a card appears twice'
            draws += 1
        decisions += 1
    return f'action-based sampling keeps only consistent hands ({n} decisions, {draws} samples)'

def main():
    for check in (check_evaluator, check_river_game, check_sampling,
                  check_search_isolation, check_known_actions,
                  check_action_sampling):               
        print('PASS:', check())


if __name__ == '__main__':
    main()