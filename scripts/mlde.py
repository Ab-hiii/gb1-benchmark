"""
MLDE: machine-learning directed evolution, single-shot, 480 wells.

Every arm spends the same budget and runs the same loop:

    select 384 -> measure -> encode -> fit -> predict the unmeasured
    -> screen the top 96 -> report

Only three pieces change between arms, and each is a plain function in one
of the three registries below:

    SELECTORS   how the training set is chosen
    ENCODERS    how a 4-letter code becomes numbers
    MODELS      what is fitted to the training labels

Leakage discipline. A campaign may only read fitness through a Meter, which
counts every distinct variant screened and raises if the budget is exceeded.
Nothing in a campaign reads the landscape in bulk, and nothing tells a
campaign whether its picks hit FWAA. Grading happens afterwards in
summarise(), from the labels the campaign paid for.

usage: python mlde.py outputs/gb1_oracle.csv [n_seeds] [arm ...]
"""
import sys
import time
import random
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor)
from sklearn.model_selection import KFold, cross_val_score

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from results import log_run

AAS = "ACDEFGHIKLMNPQRSTVWY"
POS = [39, 40, 41, 54]
WT = "VDGV"
TRAIN_WELLS = 384
TEST_WELLS = 96
BUDGET = TRAIN_WELLS + TEST_WELLS       # 480
BASE_SEED = 42
GEORGIEV_CSV = "data/georgiev_params.csv"


# ----------------------------------------------------------------- oracle

def load(path):
    df = pd.read_csv(path)
    return dict(zip(df["variant"], df["fitness"]))


class Meter:
    """The only way a campaign may read fitness.

    Holds the campaign's own lab notebook: variant -> measured fitness.
    Re-reading a variant it already screened is free, as in a real lab;
    a new variant costs a well, and going over budget raises.
    """

    def __init__(self, oracle, budget=BUDGET):
        self._oracle = oracle                 # not readable in bulk by a campaign
        self._screenable = frozenset(oracle)  # which variants exist is public
        self.budget = budget
        self.labels = {}

    def screenable(self, variant):
        """Was this variant measured in the published dataset? Knowing this
        is not a label - it is which wells a lab could fill at all."""
        return variant in self._screenable

    def measure(self, variants):
        """Screen variants, returning their fitness. Counts the new ones."""
        out = []
        for v in variants:
            if v not in self.labels:
                if len(self.labels) >= self.budget:
                    raise RuntimeError(
                        f"budget exhausted: {len(self.labels)} wells used, "
                        f"tried to screen {v}")
                self.labels[v] = self._oracle[v]
            out.append(self.labels[v])
        return out

    @property
    def used(self):
        return len(self.labels)


# -------------------------------------------------------------- selectors
# A selector picks the training set. Signature: (meter, n, rng) -> list of
# variants it measured. `meter` stands in for the raw fitness dict so that
# every label a selector consumes is counted - the DE selectors must read
# labels to make their greedy choices, and those reads are training labels.

def greedy_walk(meter, start):
    """One greedy single-mutant walk with ideal coverage, as de_walk.py.

    Locks one position per round over four rounds. Returns the distinct
    variants it screened.
    """
    cur = start
    open_pos = [0, 1, 2, 3]
    measured = set()

    cur_f = meter.measure([cur])[0] if meter.screenable(cur) else -1.0
    if meter.screenable(cur):
        measured.add(cur)

    for _ in range(4):
        best_v, best_f, best_p = cur, cur_f, open_pos[0]
        for p in open_pos:
            for aa in AAS:
                v = cur[:p] + aa + cur[p + 1:]
                if meter.screenable(v):
                    f = meter.measure([v])[0]
                    measured.add(v)
                    if f > best_f:
                        best_v, best_f, best_p = v, f, p
        cur, cur_f = best_v, best_f
        open_pos.remove(best_p)

    return measured


def select_random(meter, n, rng):
    """n variants uniform from the measured pool."""
    pool = sorted(meter._screenable)
    picks = rng.sample(pool, n)
    meter.measure(picks)
    return picks


def select_de_seeded(meter, n, rng):
    """A greedy walk from wild-type, then a second from a random start.
    Training data is every distinct variant the two walks screened (~376),
    so this arm trains on what a DE campaign would already have on file.

    The wild-type walk is deterministic, so seed-to-seed variance in this
    arm comes only from the second walk's start.
    """
    measured = greedy_walk(meter, WT)
    start2 = rng.choice(sorted(meter._screenable))
    measured |= greedy_walk(meter, start2)
    return sorted(measured)


def select_de_mixed(meter, n, rng):
    """A greedy walk from wild-type (~189 distinct), topped up to n with
    uniform random draws."""
    measured = greedy_walk(meter, WT)
    pool = sorted(meter._screenable - measured)
    fill = rng.sample(pool, n - len(measured))
    meter.measure(fill)
    return sorted(measured) + fill


def select_esm(meter, n, rng):
    raise NotImplementedError(
        "esm selector not built yet: needs `pip install fair-esm` and a "
        "~2.5GB ESM-1v download. Score is the sum of four masked-position "
        "log-odds, so it is four forward passes for the whole landscape.")


SELECTORS = {
    "random": select_random,
    "de_seeded": select_de_seeded,
    "de_mixed": select_de_mixed,
    "esm": select_esm,
}


# --------------------------------------------------------------- encoders
# An encoder turns a list of 4-letter codes into a feature matrix.

def encode_onehot(variants):
    """4 positions x 20 amino acids = 80 features. Feature (p*20 + i) is 1
    when position p holds AAS[i]."""
    index = {aa: i for i, aa in enumerate(AAS)}
    X = np.zeros((len(variants), 80), dtype=np.float32)
    for row, v in enumerate(variants):
        for p, aa in enumerate(v):
            X[row, p * 20 + index[aa]] = 1.0
    return X


_georgiev = None


def _load_georgiev():
    """19 physicochemical parameters per amino acid, Georgiev 2009
    (doi:10.1089/cmb.2008.0173), via the ProFET transcription that
    Wittmann's MLDE also uses. Built into data/georgiev_params.csv by
    scripts/fetch_georgiev.py - these are published numbers, not invented."""
    global _georgiev
    if _georgiev is None:
        df = pd.read_csv(GEORGIEV_CSV).set_index("aa")
        cols = [f"gg{i}" for i in range(1, 20)]
        _georgiev = {aa: df.loc[aa, cols].to_numpy(dtype=np.float32)
                     for aa in AAS}
    return _georgiev


def encode_georgiev(variants):
    """4 positions x 19 parameters = 76 features."""
    table = _load_georgiev()
    X = np.zeros((len(variants), 76), dtype=np.float32)
    for row, v in enumerate(variants):
        for p, aa in enumerate(v):
            X[row, p * 19:(p + 1) * 19] = table[aa]
    return X


ENCODERS = {"onehot": encode_onehot, "georgiev": encode_georgiev}


# ----------------------------------------------------------------- models

class Averaged:
    """The top few CV-ranked models, their predictions averaged."""

    def __init__(self, members, names):
        self.members = members
        self.names = names

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)


def fit_gbm(X, y, seed):
    """A single gradient boosting regressor, untuned."""
    m = GradientBoostingRegressor(random_state=seed)
    m.fit(X, y)
    return Averaged([m], ["gbm"])


def fit_panel(X, y, seed):
    """Wittmann's method: fit a panel, rank by 5-fold CV on the training
    labels only, average the top 3. The CV never leaves the training set."""
    candidates = {
        "ridge": Ridge(),
        "rf": RandomForestRegressor(random_state=seed, n_jobs=-1),
        "et": ExtraTreesRegressor(random_state=seed, n_jobs=-1),
        "gb": GradientBoostingRegressor(random_state=seed),
    }
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)

    scored = []
    for name, model in candidates.items():
        cv = cross_val_score(model, X, y, cv=folds,
                             scoring="neg_mean_squared_error")
        scored.append((cv.mean(), name, model))

    scored.sort(key=lambda t: -t[0])          # least error first
    top = scored[:3]
    for _, _, model in top:
        model.fit(X, y)
    return Averaged([m for _, _, m in top], [n for _, n, _ in top])


MODELS = {"gbm": fit_gbm, "panel": fit_panel}


# --------------------------------------------------------------- campaign

def campaign(oracle, variants, X_all, index_of, selector, model_name, seed):
    """One MLDE campaign. The loop is identical for every arm."""
    rng = random.Random(seed)
    meter = Meter(oracle, BUDGET)

    # --- training set: the selector decides, the meter counts ------
    train = SELECTORS[selector](meter, TRAIN_WELLS, rng)
    train_y = meter.measure(train)
    n_train = meter.used
    assert n_train <= TRAIN_WELLS, f"{selector} used {n_train} training wells"

    rows = [index_of[v] for v in train]
    model = MODELS[model_name](X_all[rows], np.asarray(train_y), seed)

    # --- predict every variant not yet screened --------------------
    # no labels are read here, only the model's own guesses
    screened = set(meter.labels)
    unseen_rows = np.fromiter(
        (i for i, v in enumerate(variants) if v not in screened),
        dtype=np.int64)
    pred = model.predict(X_all[unseen_rows])

    order = np.argsort(pred)[::-1][:TEST_WELLS]
    picks = [variants[unseen_rows[i]] for i in order]

    # --- 96 wells: screen the model's picks ------------------------
    pick_y = meter.measure(picks)
    assert meter.used <= BUDGET, f"{meter.used} wells used, budget {BUDGET}"

    best_i = int(np.argmax(pick_y))
    all_v, all_y = list(train) + picks, list(train_y) + list(pick_y)
    all_i = int(np.argmax(all_y))

    return {
        "wells": meter.used,
        "n_train": n_train,
        "train_mean": float(np.mean(train_y)),
        "train_max": float(np.max(train_y)),
        "best_pick": picks[best_i],
        "best_pick_f": float(pick_y[best_i]),
        "best_all": all_v[all_i],
        "best_all_f": float(all_y[all_i]),
        "n_a41": sum(1 for v in picks if v[2] == "A"),
        "members": ",".join(model.names),
    }


# -------------------------------------------------------------- reporting

ARMS = [
    ("random", "onehot", "gbm"),
    ("random", "onehot", "panel"),
    ("random", "georgiev", "panel"),
    ("de_seeded", "onehot", "panel"),
    ("de_mixed", "onehot", "panel"),
]


def summarise(name, res, gmax):
    """Grading path: runs after the campaign, on the labels it paid for."""
    n = len(res)
    pick_f = sorted(r["best_pick_f"] for r in res)
    all_f = sorted(r["best_all_f"] for r in res)
    hit_pick = sum(1 for r in res if r["best_pick_f"] >= gmax - 1e-9)
    hit_all = sum(1 for r in res if r["best_all_f"] >= gmax - 1e-9)
    a41_any = sum(1 for r in res if r["n_a41"] > 0)

    return {
        "arm": name, "n": n,
        "wells": np.mean([r["wells"] for r in res]),
        "n_train": np.mean([r["n_train"] for r in res]),
        "train_mean": np.mean([r["train_mean"] for r in res]),
        "hit_pick": hit_pick / n, "hit_all": hit_all / n,
        "mean_pick": sum(pick_f) / n, "median_pick": pick_f[n // 2],
        "best_ever": pick_f[-1],
        "mean_all": sum(all_f) / n, "median_all": all_f[n // 2],
        "a41_any": a41_any / n,
        "a41_mean": np.mean([r["n_a41"] for r in res]),
    }


def main(path, n_seeds=200, only=None):
    oracle = load(path)
    variants = sorted(oracle)
    index_of = {v: i for i, v in enumerate(variants)}
    gv = max(oracle, key=oracle.get)
    gmax = oracle[gv]

    arms = [a for a in ARMS if not only or f"{a[0]}_{a[1]}_{a[2]}" in only]

    print(f"\n  MLDE   single-shot   {TRAIN_WELLS} train + {TEST_WELLS} "
          f"test = {BUDGET} wells   {n_seeds} seeds")
    print(f"  {len(oracle):,} variants   global max {gv} {gmax:.3f}")
    print(f"  {len(arms)} arms: " + ", ".join(f"{s}+{e}+{m}" for s, e, m in arms))

    # encode the whole landscape once per encoder - a speedup only, the
    # features for a variant do not depend on which arm asks for them
    cache = {}
    for _, enc, _ in arms:
        if enc not in cache:
            t0 = time.time()
            cache[enc] = ENCODERS[enc](variants)
            print(f"  encoded {enc}: {cache[enc].shape} in "
                  f"{time.time()-t0:.1f}s")
    print()

    rows = []
    for selector, enc, model_name in arms:
        name = f"mlde_{selector}_{enc}_{model_name}"
        config = (f"{selector} selector, {enc} encoding, {model_name} model, "
                  f"{TRAIN_WELLS} train + top-{TEST_WELLS}")
        print(f"  {name}")
        t0 = time.time()
        res = []
        for seed in range(n_seeds):
            r = campaign(oracle, variants, cache[enc], index_of,
                         selector, model_name, BASE_SEED + seed)
            res.append(r)
            log_run(name, seed, r["wells"], r["best_pick"],
                    r["best_pick_f"], config)
            if seed == 0:
                print(f"    seed 0: trained on {r['n_train']} "
                      f"(mean fitness {r['train_mean']:.3f}), "
                      f"panel {r['members']}")
                print(f"            best of 96 {r['best_pick']} "
                      f"{r['best_pick_f']:.3f}, A at 41 in "
                      f"{r['n_a41']}/{TEST_WELLS} picks")
        el = time.time() - t0
        print(f"    {n_seeds} campaigns in {el:.0f}s "
              f"({el/n_seeds:.1f}s each)\n")
        rows.append(summarise(name, res, gmax))

    # ---------------------------------------------------------- table
    print(f"  {'='*92}")
    print(f"  {'arm':<34} {'train':>6} {'tr.mean':>8} {'hit96':>7} "
          f"{'hit480':>7} {'mean':>7} {'median':>7} {'best':>7} {'A@41':>7}")
    print(f"  {'-'*92}")
    for r in rows:
        print(f"  {r['arm']:<34} {r['n_train']:6.0f} {r['train_mean']:8.3f} "
              f"{r['hit_pick']:6.1%} {r['hit_all']:7.1%} "
              f"{r['mean_pick']:7.3f} {r['median_pick']:7.3f} "
              f"{r['best_ever']:7.3f} {r['a41_any']:6.1%}")
    print(f"  {'-'*92}")
    print(f"  train    mean distinct training wells       "
          f"tr.mean  mean fitness of the training set")
    print(f"  hit96    best of the 96 picks is {gv}        "
          f"hit480   best of training + picks is {gv}")
    print(f"  mean/median/best   of best-of-96 across seeds")
    print(f"  A@41     campaigns whose 96 picks include any A at position "
          f"41  (DE: 0.0%)")
    print()


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "outputs/gb1_oracle.csv"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    main(p, n, set(sys.argv[3:]) or None)
