import copy
import rlcard

env = rlcard.make('limit-holdem', config={'game_num_players': 3, 'seed': 0})
game = env.game
game.init_game()

while not game.is_over() and game.round_counter < 3:
    legal = game.get_legal_actions()
    game.step('call' if 'call' in legal else 'check')

print('round:', game.round_counter)
print('public cards:', [c.get_index() for c in game.public_cards])
print('hands:', [[c.get_index() for c in p.hand] for p in game.players])
print('chips in pot:', [p.in_chips for p in game.players])

sim = copy.deepcopy(game)
while not sim.is_over():
    legal = sim.get_legal_actions()
    sim.step('check' if 'check' in legal else 'call')

print('simulated payoffs:', sim.get_payoffs())
print('original game still over?', game.is_over())