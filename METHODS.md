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

Gradient boosting is the stronger model and carries the headline numbers. Both
LightGBM and `sklearn.HistGradientBoostingRegressor` are implemented
(`lgbm_fit_predict`, `gbm_fit_predict`) and compared head to head on the same
splits rather than asserted to be equivalent; the comparison is in the README.

**LightGBM on Apple Silicon.** It needs an OpenMP runtime, and this is a real
trap: `brew install libomp` installs an **x86_64** dylib whenever Homebrew is the
Intel build under Rosetta (`HOMEBREW_PREFIX=/usr/local`), which an arm64
LightGBM wheel cannot load. The wheel's baked rpaths point at
`/opt/homebrew/opt/libomp`, which does not exist on such a machine.

No new install is needed. The scikit-learn and PyTorch wheels already ship an
arm64 `libomp.dylib`, so `scripts/fix_lightgbm_openmp.sh` reuses one:

```bash
cp .venv/lib/python3.11/site-packages/sklearn/.dylibs/libomp.dylib \
   .venv/lib/python3.11/site-packages/lightgbm/lib/
install_name_tool -add_rpath @loader_path \
   .venv/lib/python3.11/site-packages/lightgbm/lib/lib_lightgbm.dylib
```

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

---

# Round two: the computationally heavy methods

The first round produced two negative results — a thermodynamic ensemble and a
frozen RNA language model both failed to improve on loop-anchored structural
features. Each of those came with a falsifier, and this round tests them.

## 1. Fine-tuning RNA-FM end to end (`src/a51_rna_binding/finetune.py`)

The obvious objection to "frozen RNA-FM does not help" is that freezing is the
problem. So the encoder is trained: RNA-FM plus a mean/max-pooled head,
conditioned on the protein at the head rather than the encoder (with three
proteins there is nothing for a 100M-parameter encoder to learn about protein
sequence). Discriminative learning rates, one-cycle schedule, early stopping on
a site-grouped inner validation slice.

## 2. A base-pair graph neural network (`src/a51_rna_binding/gnn.py`)

The "graphs" direction from the problem statement: nucleotides as nodes,
backbone and base pairs as edges. Backbone and pairing get **separate weight
matrices**, because "next along the chain" and "paired with" are different
relations and averaging them discards the structure. Sites are ≤27 nt, so a
dense adjacency is 27×27 and message passing is a batched matmul — no graph
library, ~250k parameters. With 9,850 distinct sites anything larger would
memorise.

This also re-tests the leakage falsifier: ridge showed no row-random inflation
and boosting showed +0.028, so a network trained per site is the stronger test.

## 3. Richer structural features (`structural_features_plus`)

L1 encodes each position independently. Binding depends on local context in the
fold, so L1b adds dinucleotides at adjacent loop-anchored offsets, explicit
bulge geometry per arm and depth, helix decomposition, and arm asymmetry.

`wt_alignment_features` additionally aligns each variant to each wild type **by
loop coordinate** and records which positions differ, rather than collapsing it
to one edit distance. **This is circular on S3**, which is defined by distance to
the wild types, and is reported on S1/S2 only.

## 4. RibonanzaNet (`multimolecule/ribonanzanet`)

A second RNA model, trained on chemical mapping rather than masked language
modelling, so it tests whether the RNA-FM result is model-specific. 11.4M
parameters, hidden 256. Note this is an **unofficial** MultiMolecule port
(AGPL-3.0); the official weights are distributed through Kaggle.

## 5. ZHMolGraph-style network guidance (`src/a51_rna_binding/network_guided.py`)

ZHMolGraph runs a GNN over the known RNA-protein interaction network with
language-model embeddings as node features. Adapting it needs one honest
adjustment: this network is bipartite with **three** protein nodes, and under any
site-grouped split a test RNA has *no* edges in the training graph, so bipartite
message passing from its own neighbours returns nothing.

What transfers is the other half of the idea — propagate labels along RNA-RNA
similarity, so an unmeasured site inherits from the measured sites it resembles.
All propagation is computed per fold from training labels only.

This makes a sharp, falsifiable prediction: on S2, where every test site is
*guaranteed* to have no training relative within 3 edits, propagation must
collapse to nothing. If it does not, the split is not doing what we claim.

## 6. ESM-2 protein embeddings (`src/a51_rna_binding/protein_embed.py`)

The amino-acid composition descriptor failed badly in round one — by composition
MS2 sits closer to PP7 than to Qβ, inverting the real homology. ESM-2 gets the
geometry right:

| pair | ESM-2 cosine | sequence identity |
|---|---|---|
| MS2–Qβ | 0.9897 | 0.293 |
| PP7–Qβ | 0.9712 | 0.241 |
| PP7–MS2 | 0.9625 | 0.202 |

Exact rank agreement. Whether that *helps* leave-one-protein-out is a separate
question, and with three proteins any representation remains a three-point
lookup.

## 7. A binder classifier (`lgbm_classifier_fit_predict`)

The regressor compresses the dynamic range by about 52%: predicted standard
deviation 3.80 against 7.85 measured. It orders design families correctly
(r = 0.92 across family means) but pulls the extremes toward the mean. §7.3
showed hand-crafted structural features are exhausted, so the remaining lever is
the **loss**, not the features.

A classifier is never asked to reproduce the magnitude — only to separate the
~12% of pairs that bind — so compression cannot penalise it the same way. It is
evaluated on AUPRC and precision-at-k and deliberately **not** on Pearson r: a
probability is not an rscore, and correlating the two would be meaningless.

The threshold is applied to the raw `rscore` at 3.5, matching the dataset's own
definition of a strong binder.

## 8. A coverage bug worth recording

`split_lopo_strict` (S5: unseen protein **and** unseen site) was implemented and
tested from the start, but it was never added to `all_splits()`. Every sweep that
iterated over `all_splits()` therefore silently skipped the hardest split, and
only the one experiment that constructed it directly ever reported it.

This is the kind of gap that does not announce itself: nothing failed, the tables
just quietly had one fewer row than they should have. It was found by auditing
the rung × split coverage matrix rather than by any test. The matrix is now part
of the audit in the README.
