"""
Greedy walk with NNK colony sampling, at a 480-well budget.

A real site-saturation library is made with an NNK degenerate codon:
32 codons covering 20 amino acids unevenly (Leu/Arg/Ser have 3 codons,
Trp/Met have 1) plus 1 stop codon. You pick colonies at random, so you
see duplicates and you miss some amino acids entirely.

The walk needs 10 libraries (4 positions in round 1, then 3, 2, 1).
480 wells / 10 libraries = 48 colonies each.

usage: python de_walk_nnk.py outputs/gb1_oracle.csv [n_seeds] [colonies]
"""
import sys
import random
import pandas as pd

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from results import log_run

POS = [39, 40, 41, 54]
BUDGET = 480
N_LIBRARIES = 10
COLONIES = BUDGET // N_LIBRARIES      # 48
WT = "VDGV"

# amino acid -> number of NNK codons (computed from the genetic code)
NNK_CODONS = {'A': 2, 'C': 1, 'D': 1, 'E': 1, 'F': 1, 'G': 2, 'H': 1,
              'I': 1, 'K': 1, 'L': 3, 'M': 1, 'N': 1, 'P': 2, 'Q': 1,
              'R': 3, 'S': 3, 'T': 2, 'V': 2, 'W': 1, 'Y': 1}
STOP_CODONS = 1                        # TAG, a dud well

# flat list of 32 outcomes to draw from; None = stop codon
NNK_POOL = ([aa for aa, n in NNK_CODONS.items() for _ in range(n)]
            + [None] * STOP_CODONS)


def load(path):
    df = pd.read_csv(path)
    return dict(zip(df["variant"], df["fitness"]))


def pick_colonies(rng, n):
    """Draw n colonies from an NNK library. Returns the distinct amino
    acids observed. Stop codons are dud wells - they cost budget, give
    no data."""
    drawn = [rng.choice(NNK_POOL) for _ in range(n)]
    return {aa for aa in drawn if aa is not None}


def walk(start, fit, rng, colonies=COLONIES, trace=False):
    """One greedy walk using NNK libraries. Returns (best, fitness, wells)."""
    cur = start
    open_pos = [0, 1, 2, 3]
    wells = 0
    seen = {start: fit.get(start, 0)}

    for rnd in range(1, 5):
        best_v, best_f, best_p = cur, fit.get(cur, -1), open_pos[0]
        for p in open_pos:
            observed = pick_colonies(rng, colonies)
            wells += colonies                   # every colony costs a well
            for aa in observed:
                v = cur[:p] + aa + cur[p+1:]
                if v in fit:
                    seen[v] = fit[v]
                    if fit[v] > best_f:
                        best_v, best_f, best_p = v, fit[v], p
        if trace:
            n_open = len(open_pos)
            if best_v == cur:
                print(f"    round {rnd}: {n_open} libraries x {colonies} "
                      f"colonies -> nothing better, lock pos {POS[best_p]}")
            else:
                print(f"    round {rnd}: {n_open} libraries x {colonies} "
                      f"colonies -> {cur} -> {best_v}  {best_f:.3f}  "
                      f"lock pos {POS[best_p]} = {best_v[best_p]}")
        cur = best_v
        open_pos.remove(best_p)

    best = max(seen, key=seen.get)
    return best, seen[best], wells


def main(path, n_seeds=200, colonies=COLONIES):
    fit = load(path)
    gv = max(fit, key=fit.get)
    gmax = fit[gv]

    print(f"\n  GREEDY WALK + NNK   {colonies} colonies x {N_LIBRARIES} "
          f"libraries = {colonies*N_LIBRARIES} wells")
    print(f"  {len(fit):,} variants   global max {gv} {gmax:.3f}")

    # what the library actually delivers
    p_miss = (1 - 1/32) ** colonies
    exp_aa = sum(1 - (1 - c/32)**colonies for c in NNK_CODONS.values())
    print(f"  at {colonies} colonies: see ~{exp_aa:.1f}/20 amino acids, "
          f"miss any given rare one {p_miss:.0%} of the time\n")

    print("  example campaign from wild-type:")
    rng = random.Random(42)
    v, f, w = walk(WT, fit, rng, colonies, trace=True)
    print(f"    best {v} {f:.3f}   ({w} wells)\n")

    print(f"  {'-'*54}")
    rng = random.Random(42)
    res = []
    for seed in range(n_seeds):
        v, f, w = walk(WT, fit, rng, colonies)
        res.append((v, f, w))
        log_run("greedy_walk_nnk", seed, w, v, f,
                f"{colonies} colonies x {N_LIBRARIES} libraries")
    fits = sorted(r[1] for r in res)
    hits = sum(1 for r in res if r[1] >= gmax - 1e-9)
    endpoints = {}
    for r in res:
        endpoints[r[0]] = endpoints.get(r[0], 0) + 1

    print(f"  {n_seeds} campaigns from wild-type")
    print(f"    hit rate   {hits/len(res):6.2%}")
    print(f"    mean best  {sum(fits)/len(fits):6.3f}")
    print(f"    median     {fits[len(fits)//2]:6.3f}")
    print(f"    worst      {fits[0]:6.3f}")
    print(f"    best       {fits[-1]:6.3f}")
    print(f"    wells      {res[0][2]:6d}")
    print(f"\n    distinct endpoints reached: {len(endpoints)}")
    top = sorted(endpoints.items(), key=lambda x: -x[1])[:5]
    for v, c in top:
        print(f"      {v}  {fit[v]:6.3f}   {c/len(res):5.1%} of campaigns")
    print()


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "outputs/gb1_oracle.csv"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    c = int(sys.argv[3]) if len(sys.argv) > 3 else COLONIES
    main(p, n, c)