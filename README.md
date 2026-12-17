# River Decisions in Three-Player Limit Hold'em

CS 4100 final project (Xinwen Zhang). Q-learning and Monte Carlo rollout search for the
river betting round of three-player fixed-limit Texas Hold'em, built on RLCard 1.2.0.
Search can sample the opponents' hidden cards at random or with action-based
(rejection) sampling, which keeps only hands that match the opponents' river actions.

## Setup (Mac, conda)

```
conda create -n poker python=3.10 -y
conda activate poker
pip install rlcard==1.2.0 numpy matplotlib
```

## Run

From this folder (the one that contains `poker_river/`):

```
python -m poker_river.tests
python -m poker_river.run_all --quick
python -m poker_river.run_all
```

- `tests` runs the six correctness checks (about 3 minutes).
- `run_all --quick` is a small run (under 1 minute) to check that everything works.
- `run_all` is the full experiment (about 8 minutes on a recent laptop). Results go to `results/full/`.

## Files

| File | What it does |
|---|---|
| `poker_river/cards.py` | Card encoding, 7-card hand evaluator, hand strength (exact on the river, Monte Carlo before it) |
| `poker_river/snapshots.py` | Plays each hand with RLCard up to the river (fixed strategy for every seat) and saves the river-entry state |
| `poker_river/river.py` | `RiverGame`: a fast copy of RLCard's river round, used for real river play and for simulations |
| `poker_river/policies.py` | Fixed threshold strategy and the Q-learning feature groups |
| `poker_river/qlearning.py` | Tabular Q-learning agent (epsilon-greedy, gamma = 1) |
| `poker_river/search.py` | Monte Carlo rollout search with a fixed or learned continuation strategy, and random or action-based sampling |
| `poker_river/tests.py` | Correctness checks |
| `poker_river/run_all.py` | Full pipeline: data, training, testing, diagnostics, plots |

## Outputs (`results/full/`)

| File | Content |
|---|---|
| `summary.csv` | Average river return and 95% CI for each method and budget, ms per decision, bias of the value predicted by search |
| `paired_differences.csv` | Paired differences between methods (same test hands) |
| `diagnostics.json` | Data sizes, parameter selection, policy disagreement, how often the agent acts again in rollouts, sampling statistics, Q-learning seeds |
| `training_curve.csv`, `fig_training_curve.png` | Validation return during Q-learning |
| `fig_return_by_budget.png` | Test return by method and simulation budget |
| `fig_decision_time.png` | Decision time by budget |
| `per_episode.csv` | One row per test episode |
| `q_table.pkl` | Trained Q-table |

## Design notes

- Seeds: training hands use seeds from 1,000,000, validation from 2,000,000, test from 3,000,000.
- Every alive seat at the river is tested as the agent (balanced seats).
- Both search versions use the same random seed at each decision, so they see the same sampled hands.
- Random sampling draws unknown cards uniformly from cards the agent cannot see.
- Action-based sampling replays the river and keeps a sampled hand only if the opponent's fixed rule,
  holding that hand, makes the same river actions. Pre-river actions are not used.
- River return = chips received at settlement minus chips added on the river.
