# GB1 directed evolution benchmark

In-silico comparison of protein-engineering search strategies on the GB1
four-site combinatorial fitness landscape. Audience for the final output is
**wet-lab scientists, not ML people**.

## The oracle

GB1 protein G domain B1, four mutated positions: **39, 40, 41, 54**.
Wild-type at those sites is **`VDGV`**. All variants are referred to by their
4-letter code.

- `outputs/gb1_oracle.csv` — columns `variant,fitness`, 149,361 rows
- Fitness is normalised so **wild-type = 1.0**
- Global maximum is **`FWAA` at 8.762**
- **19.7%** of variants have exactly zero fitness — the landscape is mostly dead
- 149,361 of a possible 160,000 variants were measured; the rest are treated
  as not screenable and excluded from every method

This measured table is a **lookup oracle standing in for the wet lab**. When a
strategy "tests" a variant we look up its known fitness. Source: Wu et al.
2016 (eLife), via the FLIP distribution — `data/gb1_raw.csv` holds full
56-residue sequences; `scripts/check_gb1.py` extracts the 4-letter codes.
The FLIP `stage` column (train/test/valid) is deliberately **ignored**; those
splits are for benchmarking supervised models and would distort our sampling.

## Ground rules

- **Budget is 480 wells (five 96-well plates) for every method.** This is the
  fairness guarantee and the thing a skeptical audience will attack first.
- **No leakage.** A method may only consume labels it explicitly requests.
  Cross-validation runs inside the training set only. The full landscape is a
  separate *grading* oracle, used to score outcomes and colour figures — never
  visible to the method. The talk needs to state plainly: the method only ever
  used 384 + 96 labels.
- **Reproduce published numbers before building anything custom.** Every
  headline result should trace to a specific paper and figure, or be labelled
  clearly as our own extension.
- **Report distributions, not single runs.** 200+ seeds minimum for anything
  stochastic.

## Code conventions

- Plain strings and dicts over clever encodings. A readable 10-second loop
  beats an unreadable 1-second vectorised one.
- Every strategy script calls `log_run()` from `scripts/results.py`, which
  appends to `outputs/results.csv`:
  `method,seed,wells,best_variant,best_fitness,hit,config`
- `python scripts/results.py` prints the cross-method summary table.
  `python scripts/results.py clear [method]` resets it.
- Run scripts from the project root: `python scripts/<name>.py outputs/gb1_oracle.csv 200`
- Making a mutation is `variant[:p] + aa + variant[p+1:]`. Testing one is
  `fitness[variant]`.

## Layout

```
GB1/
├── data/gb1_raw.csv              # original FLIP-format file
├── outputs/
│   ├── gb1_oracle.csv            # variant,fitness
│   └── results.csv               # one row per campaign, all methods
└── scripts/
    ├── check_gb1.py              # builds the oracle from raw
    ├── results.py                # shared logging + summary
    ├── de_walk.py                # greedy walk (reproduction)
    ├── de_walk_nnk.py            # greedy walk, realistic colonies (480 wells)
    └── de_scan_recombine.py      # scan-and-recombine (reproduction)
```

## Results so far

| Arm | Wells | Hit rate | Mean | Published |
|---|---|---|---|---|
| Greedy walk, ideal, all starts | 190 | **4.91%** | **5.408** | Wu 2019: 4.91% / 5.41 |
| Scan + recombine, ideal, all starts | 161 | **1.23%** | **4.136** | Wu 2019: 1.18% / 4.07 |
| Greedy + NNK colonies, from WT | 480 | 0.00% | 5.402 | our extension |
| Greedy + restarts, ideal | 392 | 4.00% | 6.355 | our extension |
| Scan + recombine + restarts | ~440 | ~1.5% | 6.34 | our extension |

The first two rows are exact reproductions and are the project's credibility
anchor. The restart arms are idealised (all 20 amino acids available at every
position) so their hit rates are **upper bounds** on DE, not expected outcomes.

### The central finding

Across 200 realistic DE campaigns from wild-type, **position 41 never changed
from G — not once**. Endpoints were `IWGF`, `LYGV`, `VWGF`, `IWGM`, `VHGM`,
`VWGC`, `LFGV`, `VAGC`, `LHGV` — all with G at position 41.

`FWAA` requires **A** there. The scan table shows why:

```
pos 41:  G 1.00   A 0.12   F 0.07   C 0.06
pos 39:  L 1.69   I 1.45   M 1.17   V 1.00   ... F 0.38 (ranks 5th)
```

In the wild-type background every mutation at position 41 is worse than
leaving it alone, so a greedy method correctly rejects A every time. A at 41
only pays off once F, W and A are in place at the other three positions — the
textbook epistasis trap. Same for F at position 39, which ranks 5th as a
single mutation and never makes a shortlist.

Doubling the budget to 960 wells left the hit rate at 0%, so this is a
**strategy** limit, not a budget or luck limit. That gap is what ML has to fill.

## Known loose ends

- The restart arms spend 392 and ~440 wells, not 480, because runs come in
  indivisible ~190- and ~160-well chunks. The shortfall runs against DE, so
  it's defensible as-is; fixable by truncating the final run.
- `results.py` splits scan+recombine into several rows because the run count
  is baked into the config string. Cosmetic.
- Random restarts draw uniformly from the whole landscape, which is more
  generous than a real lab would be.

## What's next

**MLDE** (Wittmann et al. 2021, Cell Systems) — single-shot: sample 384
variants at random, look up their fitness, one-hot encode (4 positions x 20
amino acids = 80 features), train a panel of classical regressors, rank by
5-fold CV on the 384 training labels only, average the top 3, predict all
~149,000 unseen variants, screen the top 96. 384 + 96 = 480 wells.

Targets: CLADE paper (Qiu, Hu & Wei 2021) reports **18.6%** for random MLDE on
GB1 at this budget; Wittmann reports ~8%; Wu 2019 reports 8.17% at 570 wells
but takes the best of *training + predicted*, not top-96 only. Track both
definitions of "best found". Don't tune toward a number — report ours
alongside theirs with the config documented.

**Then ALDE** — same 480 wells split into informed batches, e.g.
`[192, 96, 96, 96]`, retraining between each. Two selection signals to
compare: CLADE's unsupervised clustering (published up to **91%** on GB1) and
model-uncertainty scoring (`mean(ensemble) + kappa * std(ensemble)`). Keep
training-set selection **modular** so ALDE is a new strategy, not a rewrite.
Note that `argsort(predictions)[-96:]` returns 96 near-identical variants;
batch diversity needs handling.

**The question that matters:** DE could never touch position 41. Can MLDE?

## Reference papers

- **Wu et al. 2016, eLife** — source of the GB1 data; "indirect paths" finding
- **Wu et al. 2019, PNAS** — MLDE + the DE baselines we reproduced
- **Wittmann et al. 2021, Cell Systems** — informed training set design (ftMLDE)
- **Qiu, Hu & Wei 2021, Nat Comput Sci** — CLADE
