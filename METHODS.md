# Methods

## The label

`rscore` is not a dissociation constant. It is built from a dose-response series
across induction levels and measures how well an aptamer responds to induction at
all. Its distribution is strongly left-skewed (min −249, median −0.86): below
roughly zero the reporter simply is not repressed, and the magnitude of a large
negative value carries little information about the molecule.

This matters more than it first appears. Fitting or scoring on the raw label lets
a handful of extreme negatives dominate both the loss and the correlation. We
therefore clip the label at −20 and fit on `y = clip(rscore, −20, None)`.

The clip point is not arbitrary. Katz et al. report that repeat measurements of
the same pair agree at r = 0.76, and we use that figure as the ceiling for every
result. Reproducing it is what fixes the clip:

| label treatment | replicate agreement (n=55 pairs) |
|---|---|
| raw `rscore` | 0.636 |
| clip at −20 | **0.757** |
| clip at −10 | 0.822 |
| clip at −5 | 0.880 |
| signed log1p | 0.692 |

Only clipping at −20 reproduces the published 0.76. Clipping harder inflates the
apparent ceiling by destroying real variation. So −20 is the transform under
which our ceiling and the published one mean the same thing, and every
"% of ceiling" we quote is on that scale.

The ceiling rests on 55 replicate pairs, so it is thin: r = 0.757, 95% bootstrap
CI [0.570, 0.867]. We quote the interval wherever the point estimate is load-bearing.

## Splits

No splits are provided, and choosing them is part of the problem. 97% of rows
share their RNA site with another row, because each site is measured against up
to three proteins. Every honest split here therefore groups by `aptamer_rna`.

| split | what it asks | honest |
|---|---|---|
| S0 row-random | nothing; included to measure the inflation it is supposed to cause | no |
| S1 site | a site never measured, against a known protein | yes |
| S2 cluster | a site with no relative within 3 edits anywhere in training | yes |
| S3 edit-shell | train ≤6 edits from a wild type, test ≥10 | yes |
| S4 LOPO | a coat protein never seen in training | yes |
| S5 LOPO-strict | an unseen protein *and* an unseen site | yes |

**Clustering.** Single linkage is unusable on this library. It is a dense
mutational scan, so neighbours chain: at a 3-edit threshold 83.5% of sites
collapse into one cluster, and a 5-fold split over those clusters is meaningless.
We use greedy centroid (CD-HIT style) clustering instead, which bounds each
cluster's radius — 3,588 clusters, largest 3.1% of sites.

Greedy clustering still lets two clusters touch at their boundary, so we
additionally **prune** every test row whose site has any training site within 3
edits. That turns S2's claim into a property we enforce rather than hope for, and
it is asserted in `tests/test_harness.py`. Pruning costs roughly three quarters
of each test fold, which is the honest price of the guarantee.

**Leakage columns.** `design_class` is prefixed with the protein the variant was
designed against (`ms2_`, `pp7_`, `qb_`). It encodes design intent and is
excluded from every feature matrix, along with the edit-distance and id columns;
a test asserts none of them reach the model.

## The ablation ladder

Each rung adds one source of information and is evaluated on every split, so a
rung that fails is still a reported result.

- **L0 sequence** — k-mer counts (k=1–4) and a 5′-anchored one-hot. In-data baseline.
- **L1 structure** — adds loop-anchored features built from the provided dot-bracket.
- **L2 ensemble** — adds ViennaRNA thermodynamic ensemble terms. Outside information.
- **L3 language model** — adds frozen RNA-FM embeddings. Outside information.

### Loop-anchored coordinates

The single idea doing most of the work in L1. These sites are hairpins of 14–27
nt, and the positions that decide binding sit far apart in sequence but adjacent
in the fold. Indexing from the 5′ end makes a 19-nt and a 25-nt site
incomparable. We instead index outwards from the hairpin loop: 0 is loop
interior, −1 is the base pair closest to the loop on the 5′ side, +1 its partner,
and so on. A base pair then has a stable coordinate across sites of different
length, and the model can learn "the identity of the pair two steps from the
loop" as one feature rather than rediscovering it at every offset.

On top of that we encode base-pair identity by distance from the loop (AU, UA,
GC, CG, GU, UG, or unpaired — the last being how a bulge is represented), and
scalar hairpin geometry.

## Models

Closed-form ridge is the common denominator across every rung: deterministic,
with no tuning noise, so a difference between two rows is a difference in the
information supplied rather than in optimiser luck. It is solved through the
Gram matrix, which makes re-solving for another regularisation strength nearly
free and the built-in alpha search cheap.

Gradient boosting (`sklearn.HistGradientBoostingRegressor`) is the stronger model
and carries the headline numbers. LightGBM was the first choice but its macOS
wheel requires a `libomp` that is not installed here; the two are equivalent for
this purpose.

For trees the protein is appended as three one-hot columns rather than interacted
with every RNA feature — trees construct interactions themselves, so the
interacted form triples the width for nothing. For ridge the interacted form is
used, since a linear model cannot build the interaction on its own.

## Reproducing

```bash
uv venv && uv pip install numpy pandas scipy scikit-learn matplotlib ViennaRNA rapidfuzz torch multimolecule pytest
.venv/bin/python scripts/compute_ensemble.py      # L2 features  (~5 s)
.venv/bin/python scripts/compute_embeddings.py    # L3 features  (RNA-FM)
.venv/bin/python scripts/run_ablation.py --models gbm --rungs L0_sequence L1_structure L2_ensemble
.venv/bin/python scripts/run_lopo.py
.venv/bin/python scripts/run_attribution.py
.venv/bin/python -m pytest tests/ -q
```
