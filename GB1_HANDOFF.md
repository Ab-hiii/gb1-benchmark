# GB1 benchmark — project handoff

Paste this into a new chat to pick the project up.

---

## Problem statement

A protein engineer who wants to improve a protein has a fixed screening
budget — say five 96-well plates, 480 variants — and a combinatorial library
far larger than that budget. **Where should those 480 wells go?**

The conventional answer is directed evolution: mutate one position at a time,
keep the best, repeat. It is the standard of the field and it works. But on a
landscape with epistasis — where mutations only pay off in combination — it
provably cannot reach certain variants, no matter how many plates you throw
at it.

Machine-learning-assisted directed evolution (MLDE) claims to fix this: spend
most of your budget measuring a scattered sample, train a model, let it screen
the remaining ~149,000 variants in silico, and physically test only its top
picks. Published hit rates range from ~8% to 91% depending on method, against
DE's ~5%.

**This project tests that claim, under a controlled budget, with numbers that
reproduce the published literature.**

Concretely:

1. Reproduce the published DE baselines exactly, so the comparison can't be
   dismissed as a strawman — the baselines are the Arnold lab's own, from their
   own papers, on their own data.
2. Build DE, MLDE and ALDE arms that all spend **exactly the same 480 wells**,
   so the only thing that differs is strategy.
3. Explain *why* the difference exists, in terms a wet-lab scientist recognises
   — not "the model is better" but "DE structurally cannot see this, and here
   is the specific residue it misses."

The deliverable is a talk for **wet-lab scientists, not ML people**, backed by
a small reproducible codebase. The bar: being able to say *"I ran this locally
and got X, which matches paper Y."*

---

## The oracle

GB1 (protein G domain B1), four mutated positions: **39, 40, 41, 54**.
Wild-type at those sites is **`VDGV`**. Variants are referred to by their
4-letter code.

- `outputs/gb1_oracle.csv` — columns `variant,fitness`, 149,361 rows
- Fitness normalised so **wild-type = 1.0**
- Global maximum is **`FWAA` at 8.762**
- **19.7%** of variants have exactly zero fitness — the landscape is mostly dead
- 149,361 of a possible 160,000 were measured; the rest are excluded from
  every method as not screenable

This measured table is a **lookup oracle standing in for the wet lab** — when a
strategy "tests" a variant, we look up its known fitness. Source: Wu et al.
2016 (eLife), via the FLIP distribution. `data/gb1_raw.csv` holds full
56-residue sequences; `scripts/check_gb1.py` extracts the 4-letter codes. The
FLIP `stage` column (train/test/valid) is deliberately **ignored** — those
splits are for benchmarking supervised models and would distort our sampling.

---

## Ground rules

- **480 wells (five 96-well plates) for every method.** This is the fairness
  guarantee and the first thing a skeptical audience will attack.
- **No leakage.** A method may only consume labels it explicitly requests.
  Cross-validation runs inside the training set only. The full landscape is a
  separate *grading* oracle, used to score outcomes and colour figures — never
  visible to the method.
- **Reproduce published numbers before building anything custom.** Every
  headline result traces to a paper and figure, or is labelled as our extension.
- **Distributions, not single runs.** 200+ seeds for anything stochastic.
- Plain strings and dicts over clever encodings. A readable 10-second loop
  beats an unreadable 1-second vectorised one.

---

## What's built and validated

| Arm | Wells | Hit rate | Mean | Status |
|---|---|---|---|---|
| Greedy walk, ideal coverage, all starts | 190 | **4.91%** | **5.408** | ✅ matches Wu 2019 (4.91% / 5.41) |
| Scan + recombine, ideal, all starts | 161 | **1.23%** | **4.136** | ✅ matches Wu 2019 (1.18% / 4.07) |
| Greedy walk + NNK colonies, from WT | **480** | 0.00% | 5.402 | our realistic DE arm |
| Greedy walk + restarts, ideal | 392 | 4.00% | 6.355 | our extension |
| Scan + recombine + restarts | ~440 | ~1.5% | 6.34 | our extension |

The first two rows are exact reproductions and are the project's credibility
anchor. The restart arms are idealised — all 20 amino acids available at every
position — so their hit rates are **upper bounds** on DE, not expected outcomes.

### Method details

**Greedy walk.** Start at wild-type. Each round, test every amino acid at every
position not yet locked; whichever single change scores highest gets locked.
Four rounds, four positions. 76 + 57 + 38 + 19 = 190 lookups. The position
order is not chosen — it falls out of the scores. Testing all 20 (not 19) means
"keep what's there" is a legal move, which matters: an earlier version forced a
change every round and produced walks that ended *below* their start.

**Scan and recombine.** Phase 1: test all 76 single mutants of the start,
ranking each position. Phase 2: take the top 3 amino acids per position, build
all 3⁴ = 81 combinations, test them. 161 lookups.

**NNK colonies.** Real labs can't test all 20 amino acids — they order a
degenerate NNK codon (32 codons covering 20 amino acids unevenly: Leu/Arg/Ser
get 3 codons each, Trp/Met get 1, plus 1 stop codon) and pick colonies at
random. Duplicates and stop-codon duds cost wells. 10 libraries × 48 colonies =
**exactly 480**. At that depth you see ~17 of 20 amino acids and miss any given
rare one 22% of the time.

**Restarts.** The ideal-coverage methods cost less than 480, so leftover budget
goes to a second or third campaign from a random start, keeping the best.

---

## The central finding

Across 200 realistic NNK campaigns from wild-type, **position 41 never changed
from G — not once**. Endpoints were `IWGF`, `LYGV`, `VWGF`, `IWGM`, `VHGM`,
`VWGC`, `LFGV`, `VAGC`, `LHGV` — all with G at position 41.

`FWAA` requires **A** there. The scan table shows why:

```
pos 41:  G 1.00   A 0.12   F 0.07   C 0.06
pos 39:  L 1.69   I 1.45   M 1.17   V 1.00   ... F 0.38 (ranks 5th)
```

In the wild-type background every mutation at position 41 is worse than leaving
it alone, so a greedy method correctly rejects A every time. A at 41 only pays
off once F, W and A are in place at the other three positions. Same for F at
position 39, which ranks 5th as a single mutation and never makes a shortlist.

**Doubling the budget to 960 wells left the hit rate at 0.00%** (mean rose
5.402 → 5.692, endpoints collapsed from 10 to 4). More screening reduces
*variance*, not the ceiling. So this is a **strategy** limit, not a budget or
luck limit — which is the setup for everything that follows.

Illustrative contrast: a walk starting from `FWAV` (fitness 0.252, nearly dead)
reaches `FWAA` in one move. Wild-type, perfectly healthy, climbs confidently to
5.772 and stops forever. Same algorithm, different starting point.

---

## What's next

**MLDE** (Wittmann et al. 2021, Cell Systems) — single-shot: sample 384
variants, look up their fitness, encode, train, predict all ~149,000 unseen,
screen the top 96. 384 + 96 = 480.

Build it as **one script with swappable parts** — selector, encoder, model —
not six scripts, so ALDE becomes a new selector rather than a rewrite.

Six arms planned:

| # | Selector | Encoder | Model | Target |
|---|---|---|---|---|
| 1 | random | one-hot | single GBM | sanity check |
| 2 | random | one-hot | panel top-3 | 8% (Wittmann) / 18.6% (CLADE) |
| 3 | random | Georgiev | panel top-3 | ≈ arm 2 (Wittmann found no difference) |
| 4 | DE-seeded | one-hot | panel top-3 | unknown, our idea |
| 5 | DE + random mix | one-hot | panel top-3 | unknown, our idea |
| 6 | ESM-1v focused | one-hot | panel top-3 | unknown, risky on GB1 |

**STATUS AS OF HANDOFF: [FILL IN — last known state was arm 2 of 5 running
on 25 Oct 2026; results unknown.]**

Notes on the arms:

- **Panel** = ridge, random forest, extra trees, gradient boosting → rank by
  5-fold CV on the 384 training labels only → average the top 3. Wittmann's
  method, citable.
- **DE-seeded** uses DE as a focusing mechanism instead of a zero-shot
  predictor. Expect it to *underperform*: DE only measures variants within 1–2
  mutations of a single path, so the training set is high-fitness but has
  almost nothing with 3–4 mutations, which is where `FWAA` lives. A clear
  failure here is a good result — it demonstrates Wittmann's thesis that
  high-fitness data ≠ informative data.
- The `de_seeded` walk from `VDGV` is deterministic, so roughly half that arm's
  training set is identical across all seeds. Low variance by design.
- **ESM-1v** needs `pip install fair-esm` and a ~2.5GB download. Scoring is
  cheap once installed: mask each of the four positions with the rest at
  wild-type, read log-odds per amino acid, sum the four. Four forward passes
  for the whole landscape. Caution: ESM scores additively and so is blind to
  epistasis, and `FWAA` is built from individually-poor residues — an honest
  negative is an acceptable outcome.

**Then ALDE** — same 480 split into informed batches, e.g. `[192, 96, 96, 96]`,
retraining between each. Two selection signals to compare: CLADE's unsupervised
clustering (published up to **91%** on GB1 at this exact budget) and model
uncertainty (`mean(ensemble) + kappa * std(ensemble)`). Note that
`argsort(predictions)[-96:]` returns 96 near-identical variants — batch
diversity needs explicit handling.

**The question that matters:** DE could never touch position 41. Can MLDE? Does
its top-96 ever contain a variant with A there?

---

## Two things that will bite

**"Best found" has two definitions** and they give different numbers:
`max(top 96)` vs `max(384 training + 96 picks)`. Wu 2019 uses the second, which
inflates hit rate because sometimes the random draw catches the peak by luck
and the model gets credit. Track both.

**The published numbers disagree** — 8%, 18.6%, 8.17% — because of different
encodings, model panels, budgets and best-found definitions. Not a
contradiction to resolve; a reason the ledger needs a config column. Don't tune
toward any one of them.

---

## Layout and conventions

```
GB1/
├── CLAUDE.md                     # project context for the VS Code extension
├── data/gb1_raw.csv              # original FLIP-format file
├── outputs/
│   ├── gb1_oracle.csv            # variant,fitness
│   └── results.csv               # one row per campaign, all methods
└── scripts/
    ├── check_gb1.py              # builds the oracle from raw
    ├── results.py                # shared logging + summary
    ├── de_walk.py                # greedy walk (reproduction + restarts)
    ├── de_walk_nnk.py            # greedy walk, realistic colonies (480 wells)
    ├── de_scan_recombine.py      # scan-and-recombine (reproduction + restarts)
    └── mlde.py                   # the six-arm MLDE script
```

- Every strategy script calls `log_run()` from `scripts/results.py`, appending
  to `outputs/results.csv`:
  `method,seed,wells,best_variant,best_fitness,hit,config`
- `python scripts/results.py` prints the cross-method summary.
  `python scripts/results.py clear [method]` resets it. Rows **append** — running
  a script twice doubles its rows.
- Run from the project root:
  `python scripts/<name>.py outputs/gb1_oracle.csv 200`
- Making a mutation is `variant[:p] + aa + variant[p+1:]`. Testing one is
  `fitness[variant]`.
- `python -u` if you want live output; Python buffers stdout to a file and a
  0-byte log mid-run is normal, not a hang.

---

## Known loose ends

- The restart arms spend 392 and ~440 wells, not 480, because runs come in
  indivisible ~190- and ~160-well chunks. The shortfall runs *against* DE, so
  it's defensible as-is; fixable by truncating the final run.
- `results.py` splits scan+recombine into several rows because the run count is
  baked into the config string. Cosmetic.
- Random restarts draw uniformly from the whole landscape — more generous than
  a real lab would be.
- A stale `mlde_random_gbm` method name may be in `results.csv` from a
  superseded script version; clear it if so.

---

## Reference papers

- **Wu et al. 2016, eLife** — source of the GB1 data; "indirect paths" finding
- **Wu et al. 2019, PNAS** — MLDE + the two DE baselines we reproduced
- **Wittmann et al. 2021, Cell Systems** — informed training set design
  (ftMLDE); their best config (ΔΔG focusing + MSA Transformer embeddings) hit
  the global max in 99.70% of 2,000 simulations
- **Qiu, Hu & Wei 2021, Nat Comput Sci** — CLADE; 18.6% for random MLDE and up
  to 91.0% for clustered batches, both at 480 wells
- **Meier et al. 2021, NeurIPS** — ESM-1v zero-shot prediction

---

## Working preferences

- Go phase by phase and check in. Show numbers before moving on.
- Keep code simple and readable.
- Explain in plain language — wet-lab audience, not ML.
- Test scripts before handing them over.
- Ask before assuming anything ambiguous.
