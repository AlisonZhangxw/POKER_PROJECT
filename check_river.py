import rlcard

env = rlcard.make(
    "limit-holdem",
    config={"game_num_players": 3, "seed": 42}
)

state, player_id = env.reset()

while not env.is_over():
    info = state["raw_obs"]

    if len(info["public_cards"]) == 5:
        print("River reached")
        print("Current player:", player_id)
        print("Own cards:", info["hand"])
        print("Public cards:", info["public_cards"])
        print("Chips committed:", info["all_chips"])
        print("Legal actions:", state["raw_legal_actions"])
        break

    # Keep players in the hand for this check.
    legal = state["raw_legal_actions"]

    if "check" in legal:
        action = "check"
    else:
        action = "call"

    state, player_id = env.step(action, raw_action=True)
else:
    print("The hand ended before the river")