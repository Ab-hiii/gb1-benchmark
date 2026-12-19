"""
Shared results logging. Every strategy script writes one row per campaign
to outputs/results.csv, so all arms end up on one comparable table.

usage from another script:

    from results import log_run, summarise

    log_run("greedy_walk_nnk", seed=0, wells=480,
            best_variant="IWGF", best_fitness=5.772, config="48 colonies")
"""
import csv
import os
from pathlib import Path

RESULTS = Path("outputs/results.csv")
GLOBAL_MAX = 8.761965656          # FWAA
GLOBAL_MAX_VARIANT = "FWAA"

FIELDS = ["method", "seed", "wells", "best_variant",
          "best_fitness", "hit", "config"]


def log_run(method, seed, wells, best_variant, best_fitness, config=""):
    """Append one campaign to outputs/results.csv."""
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    new = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "method": method,
            "seed": seed,
            "wells": wells,
            "best_variant": best_variant,
            "best_fitness": round(best_fitness, 6),
            "hit": int(best_fitness >= GLOBAL_MAX - 1e-9),
            "config": config,
        })


def log_runs(method, runs, config=""):
    """Append many campaigns at once.
    `runs` is a list of (seed, wells, best_variant, best_fitness)."""
    for seed, wells, v, f in runs:
        log_run(method, seed, wells, v, f, config)


def clear(method=None):
    """Wipe results.csv, or just one method's rows."""
    if not RESULTS.exists():
        return
    if method is None:
        RESULTS.unlink()
        return
    import pandas as pd
    df = pd.read_csv(RESULTS)
    df[df["method"] != method].to_csv(RESULTS, index=False)


def summarise():
    """Print one line per method: hit rate, mean, median, wells."""
    import pandas as pd
    if not RESULTS.exists():
        print("no results yet")
        return
    df = pd.read_csv(RESULTS)

    print(f"\n  {'method':<24} {'n':>5} {'wells':>6} {'hit rate':>9} "
          f"{'mean':>7} {'median':>7} {'best':>7}")
    print(f"  {'-'*70}")
    for (m, cfg), g in df.groupby(["method", "config"], dropna=False):
        label = m if not cfg or pd.isna(cfg) else f"{m}"
        print(f"  {label:<24} {len(g):5d} {g['wells'].mean():6.0f} "
              f"{g['hit'].mean():8.2%} {g['best_fitness'].mean():7.3f} "
              f"{g['best_fitness'].median():7.3f} {g['best_fitness'].max():7.3f}")
        if cfg and not pd.isna(cfg):
            print(f"  {'':>24} {cfg}")
    print()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "clear":
        clear(sys.argv[2] if len(sys.argv) > 2 else None)
        print("cleared")
    else:
        summarise()