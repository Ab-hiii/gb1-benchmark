# GB1 benchmark: directed evolution vs. machine-learning-assisted directed evolution

A controlled, budget-matched comparison of protein-engineering search
strategies on the GB1 four-site combinatorial fitness landscape, with the
published directed-evolution baselines reproduced exactly.

---

## The question

A protein engineer with five 96-well plates — 480 variants — faces a
combinatorial library of 160,000. Where should those wells go?

Directed evolution (DE) is the standard answer: mutate one position at a time,
keep the best, repeat. It works. But on a landscape with epistasis, where
mutations only pay off in combination, it provably cannot reach certain
variants no matter how many plates are spent.

Machine-learning-assisted directed evolution (MLDE) proposes a different
split: spend most of the budget measuring a scattered sample, train a model,
screen the remaining ~149,000 variants *in silico*, and physically test only
its top picks.

This repository tests that proposition under a fixed budget, with every arm
spending **exactly the same 480 wells**, and with the DE baselines reproducing
their published values so the comparison cannot be dismissed as a strawman.

---

## Key result

Across 200 simulated DE campaigns from wild-type using realistic NNK library
sampling, **position 41 never changed from G — not once**. Every campaign
terminated at `IWGF`, `LYGV`, `VWGF`, `IWGM`, `VHGM`, `VWGC`, `LFGV`, `VAGC`
or `LHGV`. All of them carry G at position 41.

The landscape's global maximum, `FWAA` (8.762× wild-type), requires **A** there.

The single-mutant scan explains why:

```
pos 41:  G 1.00   A 0.12   F 0.07   C 0.06
pos 39:  L 1.69   I 1.45   M 1.17   V 1.00   ...   F 0.38  (ranks 5th)
```

In the wild-type background, every mutation at position 41 is worse than
leaving it alone. A greedy method correctly rejects A on the evidence
available to it. A at position 41 only pays off once F, W and A are already
in place at the other three positions — information that single-mutation
testing cannot produce.

**Doubling the budget to 960 wells leaves the hit rate at 0.00%.** Mean fitness
rises (5.402 → 5.692) and the number of distinct endpoints collapses (10 → 4),
but the ceiling does not move. More screening reduces variance; it does not
raise the ceiling. This is a limit of the search strategy, not of the budget.

---

## Results

All arms search the same 149,361-variant measured pool. Fitness is normalised
so wild-type `VDGV` = 1.0; the global maximum is `FWAA` at 8.762.

| Arm | Wells | Hit rate | Mean fitness | Reference |
|---|---|---|---|---|
| Greedy walk, full coverage, all starts | 190 | **4.91%** | **5.408** | Wu et al. 2019: 4.91% / 5.41 |
| Scan and recombine, full coverage, all starts | 161 | **1.23%** | **4.136** | Wu et al. 2019: 1.18% / 4.07 |
| Greedy walk + NNK colonies, from wild-type | 480 | 0.00% | 5.402 | this work |
| Greedy walk + restarts, full coverage | 392 | 4.00% | 6.355 | this work |
| Scan and recombine + restarts | ~440 | ~1.5% | 6.34 | this work |

"Hit rate" is the fraction of campaigns whose final variant set contains the
global maximum.

The first two rows are exact reproductions of published values and serve as
validation that the oracle and the protocols are correct. The restart arms
assume perfect library coverage — all 20 amino acids available at every
position — and so represent **upper bounds** on DE performance rather than
expected outcomes.

MLDE arms are implemented in `scripts/mlde.py`; see *Status* below.

---

## Methods

### Greedy walk (site-saturation DE)

Start from wild-type. Each round, test all 20 amino acids at every position
not yet locked; whichever single substitution scores highest is fixed and that
position is locked. Four rounds, four positions: 76 + 57 + 38 + 19 = 190
lookups.

The order in which positions are locked is not chosen in advance — it is
determined by the scores, which is the source of the path-dependence described
in the literature.

Testing all 20 amino acids rather than 19 means "retain the current residue"
is a legal move. This matters: forcing a substitution every round produces
walks that terminate *below* their starting fitness, which a greedy algorithm
should never do.

### Scan and recombine

Phase 1 tests all 76 single mutants of the starting variant and ranks each
position. Phase 2 takes the top *N* amino acids per position and constructs
every combination — *N*⁴ variants — testing all of them. At *N* = 3 this is
81 combinations, 161 lookups total.

This is the most common workflow in practice, and it fails here for a specific
reason: amino acids that are only beneficial in combination are eliminated in
Phase 1, before recombination begins.

### NNK colony sampling

Real site-saturation libraries are built with a degenerate NNK codon: 32
codons encoding all 20 amino acids unevenly (Leu, Arg and Ser have 3 codons
each; Trp and Met have 1) plus one stop codon. Colonies are picked at random,
so duplicates and stop-codon nulls consume wells without returning new
information.

Ten libraries × 48 colonies = exactly 480 wells. At that depth roughly 17 of
20 amino acids are observed per site, and any given single-codon amino acid is
missed about 22% of the time. This is the realistic DE arm and the only one
that consumes the full budget without restarts.

### MLDE

Sample 384 variants, measure them, encode, train, predict across the ~149,000
unmeasured variants, and physically test the top 96. Total: 480 wells.

The harness in `scripts/mlde.py` is built with swappable components —
selector, encoder, model — so that additional strategies are new selectors
rather than rewrites:

- **Selectors**: uniform random; DE-seeded; DE/random mixed
- **Encoders**: one-hot (4 × 20 = 80 features); Georgiev physicochemical
  (4 × 19 = 76 features)
- **Models**: single gradient-boosting regressor; panel of four regressors
  ranked by 5-fold cross-validation with the top three averaged

**No-leakage constraint.** Cross-validation runs only within the 384 training
labels. The full landscape is a separate grading oracle used to score outcomes
and is never visible to the method. Each campaign consumes exactly 384 + 96
labels, and this is asserted in code.

---

## Data

The oracle is the GB1 four-site combinatorial landscape of Wu et al. 2016
(*eLife* 5:e16965), which measured binding of protein G domain B1 variants to
IgG-Fc by mRNA display and deep sequencing.

- Positions 39, 40, 41, 54; wild-type `VDGV`
- 149,361 of 160,000 possible variants measured
- Fitness normalised to wild-type = 1.0; global maximum `FWAA` = 8.762
- 19.7% of variants have exactly zero fitness

`data/gb1_raw.csv` is redistributed here in FLIP format for reproducibility.
`scripts/check_gb1.py` extracts the four-letter variant codes and validates
the landscape. The FLIP train/test/valid split column is deliberately ignored:
those partitions exist for benchmarking supervised models and would bias the
sampling in every arm.

Unmeasured variants are excluded from every method — they are treated as not
screenable rather than imputed.

---

## Usage

```bash
python -m venv venv && source venv/bin/activate
pip install numpy pandas scikit-learn matplotlib

# build and validate the oracle
python scripts/check_gb1.py data/gb1_raw.csv

# directed evolution arms
python scripts/de_walk.py outputs/gb1_oracle.csv 200
python scripts/de_scan_recombine.py outputs/gb1_oracle.csv 200
python scripts/de_walk_nnk.py outputs/gb1_oracle.csv 200

# machine-learning arms
python scripts/mlde.py outputs/gb1_oracle.csv 200

# cross-method summary
python scripts/results.py
```

Each strategy script writes one row per campaign to `outputs/results.csv`
(`method,seed,wells,best_variant,best_fitness,hit,config`). Rows append, so
re-running a script duplicates its entries; `python scripts/results.py clear
[method]` resets them.

Optional third argument to `de_walk_nnk.py` sets colonies per library — pass
`96` to reproduce the double-budget result.

---

## Repository

```
├── data/
│   ├── gb1_raw.csv              GB1 landscape, FLIP format
│   └── georgiev_params.csv      physicochemical encoding parameters
├── outputs/
│   ├── gb1_oracle.csv           variant,fitness — built by check_gb1.py
│   └── results.csv              one row per simulated campaign
└── scripts/
    ├── check_gb1.py             builds and validates the oracle
    ├── results.py               shared logging and summary table
    ├── de_walk.py               greedy walk: reproduction and restart variants
    ├── de_walk_nnk.py           greedy walk with NNK colony sampling
    ├── de_scan_recombine.py     scan and recombine
    ├── fetch_georgiev.py        retrieves Georgiev parameters
    └── mlde.py                  MLDE harness: selectors, encoders, models
```

---

## Status

The directed-evolution arms are complete and validated against published
values. The MLDE harness is implemented; results for the individual arms are
being collected. Active-learning arms (batched selection by clustering or by
model uncertainty) are planned but not yet implemented.

---

## Caveats

- The oracle treats the measured landscape as ground truth; no assay noise is
  simulated.
- DE is simulated within the four-site library rather than across the whole
  protein, because the oracle only covers those four positions. Every arm is
  restricted identically, so the comparison remains internally fair.
- The restart arms spend 392 and ~440 wells rather than the full 480, because
  campaigns come in indivisible chunks. The shortfall disadvantages DE.
- Restarts draw uniformly from the whole landscape, which is more permissive
  than a real campaign would be.
- Published MLDE hit rates vary (8%, 18.6%, 8.17%) with encoding, model panel,
  budget and the definition of "best found". Results here record the
  configuration used rather than targeting any single published figure.

---

## References

1. Wu, N. C., Dai, L., Olson, C. A., Lloyd-Smith, J. O. & Sun, R. Adaptation
   in protein fitness landscapes is facilitated by indirect paths. *eLife* 5,
   e16965 (2016).
2. Wu, Z., Kan, S. B. J., Lewis, R. D., Wittmann, B. J. & Arnold, F. H.
   Machine learning-assisted directed protein evolution with combinatorial
   libraries. *PNAS* 116, 8852–8858 (2019).
3. Wittmann, B. J., Yue, Y. & Arnold, F. H. Informed training set design
   enables efficient machine learning-assisted directed protein evolution.
   *Cell Systems* 12, 1026–1045 (2021).
4. Qiu, Y., Hu, J. & Wei, G.-W. Cluster learning-assisted directed evolution.
   *Nature Computational Science* 1, 809–818 (2021).
5. Meier, J. et al. Language models enable zero-shot prediction of the effects
   of mutations on protein function. *NeurIPS* (2021).
