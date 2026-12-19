"""
Directed evolution: greedy single-mutant walk, at a 480-well budget.

Each run locks one position per round over 4 rounds (~190 wells).
With a 480-well budget a campaign fits 2 runs: the first from wild-type,
then from a random start. The campaign keeps the best variant seen.

usage: python de_walk.py outputs/gb1_oracle.csv [n_seeds]
"""
import sys
import random
import pandas as pd

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from results import log_run

AAS = "ACDEFGHIKLMNPQRSTVWY"
POS = [39, 40, 41, 54]
BUDGET = 480
WT = "VDGV"


def load(path):
    df = pd.read_csv(path)
    return dict(zip(df["variant"], df["fitness"]))


def walk(start, fit, trace=False):
    """One greedy walk. Returns (best_variant, best_fitness, wells_used)."""
    cur = start
    open_pos = [0, 1, 2, 3]
    wells = 0
    seen = {start: fit.get(start, 0)}

    if trace:
        print(f"    start {cur}  {fit.get(cur, 0):.3f}")

    for rnd in range(1, 5):
        best_v, best_f, best_p = cur, fit.get(cur, -1), open_pos[0]
        for p in open_pos:
            for aa in AAS:
                v = cur[:p] + aa + cur[p+1:]
                if v in fit:
                    wells += 1
                    seen[v] = fit[v]
                    if fit[v] > best_f:
                        best_v, best_f, best_p = v, fit[v], p
        if trace:
            if best_v == cur:
                print(f"    round {rnd}: nothing better, "
                      f"lock pos {POS[best_p]} = {cur[best_p]}")
            else:
                print(f"    round {rnd}: {cur} -> {best_v}  {best_f:.3f}  "
                      f"lock pos {POS[best_p]} = {best_v[best_p]}")
        cur = best_v
        open_pos.remove(best_p)

    best = max(seen, key=seen.get)
    return best, seen[best], wells


def campaign(fit, variants, rng, trace=False):
    """Restart the walk until the 480-well budget is spent."""
    spent = 0
    best_v, best_f = None, -1
    runs = 0

    while True:
        start = WT if runs == 0 else rng.choice(variants)
        v, f, w = walk(start, fit, trace)
        if spent + w > BUDGET:
            break
        spent += w
        runs += 1
        if f > best_f:
            best_v, best_f = v, f
        if trace:
            print(f"    run {runs}: best {v} {f:.3f}   "
                  f"({w} wells, {spent}/{BUDGET} used)\n")

    return best_v, best_f, spent, runs


def main(path, n_seeds=200):
    fit = load(path)
    variants = list(fit.keys())
    gv = max(fit, key=fit.get)
    gmax = fit[gv]

    print(f"\n  GREEDY WALK   budget {BUDGET} wells   {n_seeds} seeds")
    print(f"  {len(fit):,} variants   global max {gv} {gmax:.3f}\n")

    # one traced campaign so the mechanism is visible
    print("  example campaign:")
    rng = random.Random(42)
    campaign(fit, variants, rng, trace=True)

    # reproduction check: single walk from every start, no budget
    hits = tot = 0
    for s in variants:
        _, f, _ = walk(s, fit)
        tot += f
        hits += f >= gmax - 1e-9
    n = len(variants)
    print(f"  {'-'*54}")
    print(f"  single walk, all starts (no budget cap)")
    print(f"    hit rate  {hits/n:6.2%}   Wu 2019: 4.91%")
    print(f"    mean best {tot/n:6.3f}   Wu 2019: 5.41")

    # budgeted campaigns
    rng = random.Random(42)
    res = []
    for seed in range(n_seeds):
        r = campaign(fit, variants, rng)
        res.append(r)
        log_run("greedy_walk_restart", seed, r[2], r[0], r[1],
                f"{r[3]} runs, ideal coverage")
    fits = sorted(r[1] for r in res)
    hits = sum(1 for r in res if r[1] >= gmax - 1e-9)
    print(f"\n  budgeted campaign ({BUDGET} wells, "
          f"{sum(r[3] for r in res)/len(res):.1f} runs each)")
    print(f"    hit rate  {hits/len(res):6.2%}")
    print(f"    mean best {sum(fits)/len(fits):6.3f}")
    print(f"    median    {fits[len(fits)//2]:6.3f}")
    print(f"    wells     {sum(r[2] for r in res)/len(res):6.0f}\n")


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "outputs/gb1_oracle.csv"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    main(p, n)