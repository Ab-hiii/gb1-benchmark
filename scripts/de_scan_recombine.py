"""
Directed evolution: scan and recombine, at a 480-well budget.

Phase 1 scans every single mutant of the start (~80 wells).
Phase 2 takes the top N amino acids per position and tests every
combination (N^4 wells). One run is ~161 wells at N=3, so a 480-well
campaign fits 3 runs: wild-type first, then random starts.

usage: python de_scan_recombine.py outputs/gb1_oracle.csv [n_seeds] [top_n]
"""
import sys
import random
import itertools
import pandas as pd

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from results import log_run

AAS = "ACDEFGHIKLMNPQRSTVWY"
POS = [39, 40, 41, 54]
BUDGET = 480
TOP_N = 3
WT = "VDGV"


def load(path):
    df = pd.read_csv(path)
    return dict(zip(df["variant"], df["fitness"]))


def scan_recombine(start, fit, top_n=TOP_N, trace=False):
    """One scan-and-recombine run. Returns (best, fitness, wells)."""
    wells = 0
    seen = {start: fit.get(start, 0)}
    ranked = {}

    # phase 1: every single mutant
    for p in range(4):
        s = []
        for aa in AAS:
            v = start[:p] + aa + start[p+1:]
            if v in fit:
                wells += 1
                seen[v] = fit[v]
                s.append((aa, fit[v]))
        ranked[p] = sorted(s, key=lambda x: -x[1])

    picks = [[aa for aa, _ in ranked[p][:top_n]] for p in range(4)]

    if trace:
        print(f"    scan {start}:")
        for p in range(4):
            top = "  ".join(f"{aa} {f:.2f}" for aa, f in ranked[p][:4])
            print(f"      pos {POS[p]}  {top}   -> {' '.join(picks[p])}")

    # phase 2: every combination of the shortlists
    for combo in itertools.product(*picks):
        v = "".join(combo)
        if v in fit and v not in seen:
            wells += 1
            seen[v] = fit[v]

    best = max(seen, key=seen.get)
    if trace:
        print(f"      recombine {top_n}^4 = {top_n**4} combos  ->  "
              f"best {best} {seen[best]:.3f}")
    return best, seen[best], wells


def campaign(fit, variants, rng, top_n=TOP_N, trace=False):
    """Restart until the 480-well budget is spent."""
    spent = 0
    best_v, best_f = None, -1
    runs = 0

    while True:
        start = WT if runs == 0 else rng.choice(variants)
        v, f, w = scan_recombine(start, fit, top_n, trace)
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


def main(path, n_seeds=200, top_n=TOP_N):
    fit = load(path)
    variants = list(fit.keys())
    gv = max(fit, key=fit.get)
    gmax = fit[gv]

    print(f"\n  SCAN + RECOMBINE   top-{top_n}   budget {BUDGET} wells   "
          f"{n_seeds} seeds")
    print(f"  {len(fit):,} variants   global max {gv} {gmax:.3f}\n")

    print("  example campaign:")
    rng = random.Random(42)
    campaign(fit, variants, rng, top_n, trace=True)

    # reproduction check: one run from every start, no budget
    hits = tot = 0
    for s in variants:
        _, f, _ = scan_recombine(s, fit, top_n)
        tot += f
        hits += f >= gmax - 1e-9
    n = len(variants)
    print(f"  {'-'*54}")
    print(f"  single run, all starts (no budget cap)")
    print(f"    hit rate  {hits/n:6.2%}   Wu 2019: 1.18%")
    print(f"    mean best {tot/n:6.3f}   Wu 2019: 4.07")

    # budgeted campaigns
    rng = random.Random(42)
    res = []
    for seed in range(n_seeds):
        r = campaign(fit, variants, rng, top_n)
        res.append(r)
        log_run("scan_recombine_restart", seed, r[2], r[0], r[1],
                f"top-{top_n}, {r[3]} runs")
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
    t = int(sys.argv[3]) if len(sys.argv) > 3 else TOP_N
    main(p, n, t)