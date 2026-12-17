import rlcard
from rlcard.agents import RandomAgent

env = rlcard.make(
    "limit-holdem",
    config={"game_num_players": 3, "seed": 42}
)

agents = [
    RandomAgent(num_actions=env.num_actions)
    for _ in range(env.num_players)
]
env.set_agents(agents)

print("Players:", env.num_players)
print("Actions:", env.num_actions)

for hand in range(5):
    trajectories, payoffs = env.run(is_training=False)
    print("Hand", hand + 1, "payoffs:", payoffs)
    assert abs(sum(payoffs)) < 1e-8