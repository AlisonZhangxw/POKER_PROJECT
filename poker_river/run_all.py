import argparse
import csv
import json
import os
import pickle
import time
from multiprocessing import Pool
import numpy as np
from .policies import features, fixed_river_action
from .qlearning import QAgent
from .river import RiverGame
from .search import RolloutAgent, river_board
from .snapshots import make_snapshots

TRAIN_SEED, VAL_SEED, TEST_SEED = 1_000_000, 2_000_000, 3_000_000
BUDGETS = [10, 50, 200]
SEARCH_NAMES = ['search_fixed', 'search_learned', 'search_fixed_action', 'search_learned_action']
METHOD_ORDER = ['fixed', 'qlearning'] + SEARCH_NAMES
LABELS = {'search_fixed': 'random sampling, fixed continuation',
          'search_learned': 'random sampling, learned continuation',
          'search_fixed_action': 'action-based sampling, fixed continuation',
          'search_learned_action': 'action-based sampling, learned continuation'}
STYLE = {'search_fixed': ('tab:blue', 'o', '-'), 'search_learned': ('tab:orange', 'o', '-'),
         'search_fixed_action': ('tab:blue', 's', '--'), 'search_learned_action': ('tab:orange', 's', '--')}

CONFIG = {
    'full': dict(train_hands=8000, val_hands=1000, test_hands=4000, batch_hands=200,
                 episodes=1_000_000, eval_every=50_000, q_seeds=[0, 1, 2],
                 grid=[(0.02, 0.1), (0.02, 0.2), (0.005, 0.1), (0.005, 0.2)]),
    'quick': dict(train_hands=600, val_hands=150, test_hands=200, batch_hands=50,
                  episodes=20_000, eval_every=5_000, grid=[(0.02, 0.1)], q_seeds=[0, 1]),
}

# data
def _make(args):
    return make_snapshots(*args)

def load_snapshots(name, seed_start, n_hands, data_dir, procs):
    path = os.path.join(data_dir, f'{name}_{seed_start}_{n_hands}.pkl')
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    chunk = max(1, n_hands // (procs * 4))
    jobs = [(s, min(chunk, seed_start + n_hands - s)) for s in range(seed_start, seed_start + n_hands, chunk)]
    with Pool(procs) as pool:
        parts = pool.map(_make, jobs)
    snaps = [s for part in parts for s in part]
    with open(path, 'wb') as f:
        pickle.dump(snaps, f)
    return snaps

# one river
def play_river(snap, seat, method, q_agent=None, search=None):
    """
    Play the real river with the agent in `seat`. Opponents use the fixed strategy.
    Returns (river return, number of agent decisions, total agent decision time,
    value that search predicted for its first chosen action, or None)
    """
    game = RiverGame.from_snapshot(snap)
    hs = snap['hs']
    n_dec, t_dec = 0, 0.0
    predicted = None
    while not game.is_over():
        p = game.pointer
        if p != seat:
            game.step(fixed_river_action(game, hs[p]))
            continue
        t0 = time.perf_counter()
        if method == 'fixed':
            a = fixed_river_action(game, hs[seat])
        elif method == 'qlearning':
            a = q_agent.greedy(game, hs[seat])
        else:
            # same seed for both search versions -> same sampled hands (matched comparison)
            a = search.act(game, seat, hs[seat], seed=snap['seed'] * 10 + seat * 3 + n_dec)
            if predicted is None:
                predicted = search.last_values[a]
        t_dec += time.perf_counter() - t0
        n_dec += 1
        game.step(a)
    return game.river_return(seat), n_dec, t_dec, predicted

def evaluate_greedy(q_agent, snaps):
    total, n = 0.0, 0
    for snap in snaps:
        g = RiverGame.from_snapshot(snap)
        for seat in g.alive():
            total += play_river(snap, seat, 'qlearning', q_agent=q_agent)[0]
            n += 1
    return total / n

def evaluate_fixed(snaps):
    total, n = 0.0, 0
    for snap in snaps:
        for seat in RiverGame.from_snapshot(snap).alive():
            total += play_river(snap, seat, 'fixed')[0]
            n += 1
    return total / n

# training
def train(train_snaps, val_snaps, episodes, eval_every, alpha_min, epsilon, seed=0):
    agent = QAgent(alpha_min=alpha_min, epsilon=epsilon, seed=seed)
    rng = np.random.RandomState(seed)
    curve = [(0, evaluate_greedy(agent, val_snaps))]
    # checkpoints spaced on a log scale, plus every `eval_every` episodes
    eval_points = {int(round(x)) for x in np.logspace(2, np.log10(episodes), 13)}
    eval_points |= set(range(eval_every, episodes + 1, eval_every))
    eval_points.add(episodes)
    for ep in range(1, episodes + 1):
        snap = train_snaps[rng.randint(len(train_snaps))]
        alive = [i for i in range(3) if not snap['folded'][i]]
        agent.train_episode(snap, alive[rng.randint(len(alive))])
        if ep in eval_points:
            curve.append((ep, evaluate_greedy(agent, val_snaps)))
    return agent, curve

# evaluation
def _eval_chunk(args):
    snaps, q_path, batch_hands = args
    q_agent = QAgent.load(q_path)
    searches = {}
    for b in BUDGETS:
        searches[('search_fixed', b)] = RolloutAgent(b, 'fixed')
        searches[('search_learned', b)] = RolloutAgent(b, 'learned', q_agent=q_agent)
        searches[('search_fixed_action', b)] = RolloutAgent(b, 'fixed', sampling='action')
        searches[('search_learned_action', b)] = RolloutAgent(b, 'learned', q_agent=q_agent, sampling='action')
    rows, diag = [], {'decisions': 0, 'disagree': 0, 'by_state': {}}
    for snap in snaps:
        river_board(snap['board'])            # build once, reused by every method
        batch = (snap['seed'] - TEST_SEED) // batch_hands
        for seat in RiverGame.from_snapshot(snap).alive():
            for method in ['fixed', 'qlearning']:
                r, n, t, pv = play_river(snap, seat, method, q_agent=q_agent)
                rows.append([snap['seed'], batch, seat, method, 0, r, n, t, pv])
            for (name, b), agent in searches.items():
                r, n, t, pv = play_river(snap, seat, name, q_agent=q_agent, search=agent)
                rows.append([snap['seed'], batch, seat, name, b, r, n, t, pv])
            # Diagnostic: do the fixed and learned strategies choose different actions
            # in the river situations reached by the fixed strategy on held-out hands?
            g = RiverGame.from_snapshot(snap)
            hs = snap['hs']
            while not g.is_over():
                p = g.pointer
                a_fixed = fixed_river_action(g, hs[p])
                if p == seat:
                    a_q = q_agent.greedy(g, hs[p])
                    diag['decisions'] += 1
                    diag['disagree'] += a_q != a_fixed
                    key = f'{a_fixed}->{a_q}'
                    diag['by_state'][key] = diag['by_state'].get(key, 0) + 1
                g.step(a_fixed)
    react = {f'{name}_{b}': [agent.n_sims, agent.n_sims_reacting, agent.tries, agent.draws, agent.fallbacks]
             for (name, b), agent in searches.items()}
    return rows, diag, react

def mean_ci(values):
    values = np.asarray(values, dtype=float)
    m = values.mean()
    if len(values) < 2:
        return m, 0.0
    from math import sqrt
    # t critical value for 95% (normal approx. is fine for >= 20 batches)
    tcrit = {4: 2.776, 9: 2.262, 19: 2.093}.get(len(values) - 1, 1.96)
    return m, tcrit * values.std(ddof=1) / sqrt(len(values))

def summarize(rows, out_dir):
    import collections
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    times = collections.defaultdict(lambda: [0.0, 0])
    bias = collections.defaultdict(list)
    for seed, batch, seat, method, b, r, n, t, pv in rows:
        by[(method, b)][batch].append(r)
        if pv is not None:
            bias[(method, b)].append(pv - r)
        times[(method, b)][0] += t
        times[(method, b)][1] += n
    summary = []
    for key in sorted(by, key=lambda k: (METHOD_ORDER.index(k[0]), k[1])):
        batch_means = [np.mean(v) for _, v in sorted(by[key].items())]
        m, ci = mean_ci(batch_means)
        tt, nn = times[key]
        summary.append({'method': key[0], 'budget': key[1], 'mean_return': m, 'ci95': ci,
                        'episodes': sum(len(v) for v in by[key].values()),
                        'ms_per_decision': 1000 * tt / max(nn, 1),
                        'value_bias': float(np.mean(bias[key])) if bias[key] else '',
                        'value_bias_se': float(np.std(bias[key], ddof=1) / np.sqrt(len(bias[key]))) if bias[key] else ''})
    # paired differences per batch
    diffs = []
    def paired(a, b, label):
        da = by[a]; db = by[b]
        d = [np.mean(da[k]) - np.mean(db[k]) for k in sorted(da)]
        m, ci = mean_ci(d)
        diffs.append({'comparison': label, 'budget': a[1], 'mean_diff': m, 'ci95': ci})
    for b in BUDGETS:
        paired(('search_learned', b), ('search_fixed', b), f'search_learned - search_fixed (budget {b})')
    for b in BUDGETS:
        paired(('search_fixed', b), ('qlearning', 0), f'search_fixed (budget {b}) - qlearning')
        paired(('search_learned', b), ('qlearning', 0), f'search_learned (budget {b}) - qlearning')
    for b in BUDGETS:
        paired(('search_fixed_action', b), ('search_fixed', b), f'search_fixed_action - search_fixed (budget {b})')
        paired(('search_learned_action', b), ('search_learned', b), f'search_learned_action - search_learned (budget {b})')
        paired(('search_learned_action', b), ('search_fixed_action', b), f'search_learned_action - search_fixed_action (budget {b})')
        paired(('search_fixed_action', b), ('qlearning', 0), f'search_fixed_action (budget {b}) - qlearning')
        paired(('search_learned_action', b), ('qlearning', 0), f'search_learned_action (budget {b}) - qlearning')
    paired(('qlearning', 0), ('fixed', 0), 'qlearning vs fixed')
    for name in SEARCH_NAMES:
        for b in BUDGETS:
            paired((name, b), ('fixed', 0), f'{name} (budget {b}) vs fixed')
    with open(os.path.join(out_dir, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)
    with open(os.path.join(out_dir, 'paired_differences.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(diffs[0]))
        w.writeheader(); w.writerows(diffs)
    return summary, diffs

def plot(summary, diffs, curve, fixed_val, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # 1. training curve
    fig, ax = plt.subplots(figsize=(6, 3.6))
    pts = [c for c in curve if c[0] > 0]          # episode 0 (empty table) cannot go on a log axis
    ax.plot([c[0] for c in pts], [c[1] for c in pts], marker='o', ms=3, label='Q-learning (greedy)')
    ax.set_xscale('log')
    ax.axhline(fixed_val, color='gray', linestyle='--', label='fixed strategy')
    ax.set_xlabel('training episodes'); ax.set_ylabel('avg river return (chips)')
    ax.set_title('Validation return during Q-learning'); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'fig_training_curve.png'), dpi=150); plt.close(fig)

    # 2. paired difference from the fixed strategy, by method and budget
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for name, shift in zip(SEARCH_NAMES, [0.94, 0.98, 1.02, 1.06]):
        color, marker, ls = STYLE[name]
        pts = [d for d in diffs if d['comparison'].startswith(name + ' ') and d['comparison'].endswith('vs fixed')]
        pts.sort(key=lambda d: d['budget'])
        ax.errorbar([d['budget'] * shift for d in pts], [d['mean_diff'] for d in pts],
                    yerr=[d['ci95'] for d in pts], marker=marker, linestyle=ls, capsize=4, color=color,
                    label='search: ' + LABELS[name])
    q = [d for d in diffs if d['comparison'] == 'qlearning vs fixed'][0]
    ax.axhspan(q['mean_diff'] - q['ci95'], q['mean_diff'] + q['ci95'], color='green', alpha=0.12)
    ax.axhline(q['mean_diff'], color='green', linestyle=':', label='Q-learning alone')
    ax.axhline(0, color='gray', linestyle='--', label='fixed strategy (reference)')
    ax.set_xscale('log'); ax.set_xticks(BUDGETS); ax.set_xticklabels(BUDGETS)
    ax.set_xlabel('simulations per candidate action')
    ax.set_ylabel('difference from fixed strategy\n(chips per river, paired)')
    ax.set_title('Test results with 95% confidence intervals')
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'fig_return_by_budget.png'), dpi=150); plt.close(fig)

    # 3. decision time
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name in SEARCH_NAMES:
        color, marker, ls = STYLE[name]
        pts = [s for s in summary if s['method'] == name]
        ax.plot([s['budget'] for s in pts], [s['ms_per_decision'] for s in pts], marker=marker, linestyle=ls,
                color=color, label=LABELS[name])
    ax.set_xlabel('simulations per candidate action'); ax.set_ylabel('ms per decision')
    ax.set_title('Decision time'); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'fig_decision_time.png'), dpi=150); plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--procs', type=int, default=os.cpu_count())
    args = ap.parse_args()
    cfg = CONFIG['quick' if args.quick else 'full']
    tag = 'quick' if args.quick else 'full'
    data_dir = 'data'
    out_dir = os.path.join('results', tag)
    os.makedirs(data_dir, exist_ok=True); os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    print('1) Building river snapshots with RLCard ...', flush=True)
    train_snaps = load_snapshots('train', TRAIN_SEED, cfg['train_hands'], data_dir, args.procs)
    val_snaps = load_snapshots('val', VAL_SEED, cfg['val_hands'], data_dir, args.procs)
    test_snaps = load_snapshots('test', TEST_SEED, cfg['test_hands'], data_dir, args.procs)
    data_info = {}
    for name, snaps, n in [('train', train_snaps, cfg['train_hands']), ('val', val_snaps, cfg['val_hands']),
                           ('test', test_snaps, cfg['test_hands'])]:
        three = sum(1 for s in snaps if sum(s['folded']) == 0)
        data_info[name] = {'hands': n, 'reached_river': len(snaps), 'three_way': three}
        print(f'   {name}: {n} hands, {len(snaps)} reached the river ({three} three-way)', flush=True)

    print('2) Training Q-learning (parameter selection on validation hands) ...', flush=True)
    fixed_val = evaluate_fixed(val_snaps)
    best = None
    selection = []
    for alpha_min, eps in cfg['grid']:
        agent, curve = train(train_snaps, val_snaps, cfg['episodes'], cfg['eval_every'], alpha_min, eps)
        final = curve[-1][1]
        selection.append({'alpha_min': alpha_min, 'epsilon': eps, 'val_return': final})
        print(f'   alpha_min={alpha_min}, epsilon={eps}: validation return {final:.3f}', flush=True)
        if best is None or final > best[0]:
            best = (final, agent, curve, alpha_min, eps)
    _, q_agent, curve, alpha_min, eps = best
    q_path = os.path.join(out_dir, 'q_table.pkl')
    q_agent.save(q_path)
    print(f'   selected alpha_min={alpha_min}, epsilon={eps}; fixed strategy on validation: {fixed_val:.3f}', flush=True)
    with open(os.path.join(out_dir, 'training_curve.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['episodes', 'val_return']); w.writerows(curve)

    print('3) Testing all methods on held-out hands ...', flush=True)
    chunks = [test_snaps[i::args.procs * 4] for i in range(args.procs * 4)]
    with Pool(args.procs) as pool:
        parts = pool.map(_eval_chunk, [(c, q_path, cfg['batch_hands']) for c in chunks])
    rows = [r for p in parts for r in p[0]]
    diag = {'decisions': 0, 'disagree': 0, 'by_state': {}}
    react = {}
    for _, d, rc in parts:
        diag['decisions'] += d['decisions']; diag['disagree'] += d['disagree']
        for k, v in d['by_state'].items():
            diag['by_state'][k] = diag['by_state'].get(k, 0) + v
        for k, vals in rc.items():
            react.setdefault(k, [0] * len(vals))
            react[k] = [x + y for x, y in zip(react[k], vals)]
    with open(os.path.join(out_dir, 'per_episode.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'batch', 'seat', 'method', 'budget', 'river_return', 'decisions', 'decision_time_s',
                    'predicted_value_first_decision'])
        w.writerows(rows)

    summary, diffs = summarize(rows, out_dir)

    print('4) Robustness: Q-learning trained with other seeds ...', flush=True)
    robustness = []
    fixed_by_batch = {}
    for seed, batch, seat, method, b, r, n, t, pv in rows:
        if method == 'fixed':
            fixed_by_batch.setdefault(batch, []).append(r)
    for seed in cfg['q_seeds']:
        if seed == 0:
            agent = q_agent
        else:
            agent, _ = train(train_snaps, val_snaps[:1], cfg['episodes'], cfg['episodes'], alpha_min, eps, seed=seed)
        by_batch = {}
        for snap in test_snaps:
            batch = (snap['seed'] - TEST_SEED) // cfg['batch_hands']
            for seat in RiverGame.from_snapshot(snap).alive():
                by_batch.setdefault(batch, []).append(play_river(snap, seat, 'qlearning', q_agent=agent)[0])
        m, ci = mean_ci([np.mean(by_batch[k]) - np.mean(fixed_by_batch[k]) for k in sorted(by_batch)])
        robustness.append({'seed': seed, 'qlearning_vs_fixed': m, 'ci95': ci})
        print(f'   seed {seed}: Q-learning vs fixed {m:+.3f} +/- {ci:.3f}', flush=True)
    plot(summary, diffs, curve, fixed_val, out_dir)
    multi = {}
    for seed, batch, seat, method, b, r, n, t, pv in rows:
        if method == 'fixed':
            multi.setdefault('episodes', 0); multi['episodes'] += 1
            multi.setdefault('two_or_more_decisions', 0); multi['two_or_more_decisions'] += n >= 2
    diagnostics = {
        'data': data_info,
        'q_states_visited': len(q_agent.q),
        'parameter_selection': selection,
        'selected': {'alpha_min': alpha_min, 'epsilon': eps},
        'fixed_val_return': fixed_val,
        'policy_disagreement_rate': diag['disagree'] / max(diag['decisions'], 1),
        'policy_disagreement_counts': diag['by_state'],
        'decisions_checked': diag['decisions'],
        'share_of_rollouts_where_agent_acts_again': {k: v[1] / max(v[0], 1) for k, v in react.items()},
        'real_play_share_with_2plus_agent_decisions': multi['two_or_more_decisions'] / multi['episodes'],
        'action_sampling_tries_per_hand': {k: v[2] / max(v[3], 1) for k, v in react.items() if 'action' in k},
        'action_sampling_fallbacks': {k: v[4] for k, v in react.items() if 'action' in k},
        'q_learning_seeds': robustness,
        'runtime_minutes': (time.time() - t_start) / 60,
    }
    with open(os.path.join(out_dir, 'diagnostics.json'), 'w') as f:
        json.dump(diagnostics, f, indent=2)

    print('\nResults (average river return in chips, 95% CI over test batches):')
    for s in summary:
        name = s['method'] + (f" (budget {s['budget']})" if s['budget'] else '')
        print(f"   {name:32s} {s['mean_return']:7.3f} +/- {s['ci95']:.3f}   {s['ms_per_decision']:.2f} ms/decision")
    print('\nPaired differences:')
    for d in diffs:
        print(f"   {d['comparison']:45s} {d['mean_diff']:7.3f} +/- {d['ci95']:.3f}")
    print(f"\nPolicy disagreement (fixed vs learned): {diagnostics['policy_disagreement_rate']:.1%}")
    print(f"Done in {diagnostics['runtime_minutes']:.1f} minutes. Files are in {out_dir}/")


if __name__ == '__main__':
    main()