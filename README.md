# Learning RNA–protein interactions beyond a single assay

A51 Hackathon, 1–2 December 2026. Dataset: Katz et al., *Nat Commun* 12:1576 (2021), CC BY 4.0.

**The question.** Can function prediction on this assay be improved by bringing in
information from outside it? We answer it with an ablation ladder — each rung adds
one external source — measured on splits that each name a specific kind of
generalisation, and reported against a calibrated noise ceiling.

The short version: **structure helps, and it helps most exactly where
generalisation is hardest. A thermodynamic ensemble model and an RNA language
model both add nothing on top of it.** Two of the four "outside information"
sources we tried were negative results, and they are reported as such.

---

## 1. Calibrating the target, and the ceiling

`rscore` has a long negative tail (min −249, median −0.86). Below roughly zero the
reporter is simply not repressed and the magnitude stops meaning much, but those
values dominate both a squared loss and a correlation.

Katz et al. report that repeat measurements agree at r = 0.76. That number turns
out to pin down the right label transform:

| label treatment | replicate agreement (n = 55 pairs) |
|---|---|
| raw `rscore` | 0.636 |
| **clip at −20** | **0.757**  ← reproduces the published 0.76 |
| clip at −10 | 0.822 |
| clip at −5 | 0.880 |
| signed log1p | 0.692 |

Clipping harder keeps inflating the apparent ceiling by destroying real variation.
Clipping at −20 is the point where our ceiling and the published one mean the same
thing, so that is the scale everything below is quoted on.

The ceiling is thin — 55 pairs — so we carry its interval: **r = 0.757, 95% CI
[0.570, 0.867]**. Every "% of ceiling" should be read against that width.

## 2. A negative result on the split warning

The brief warns that a random split over rows will flatter you, because 97% of
rows share their RNA site with another row. We measured it. It does not.

Both rows are the L0 sequence rung, each with the protein encoding appropriate to
its model (interacted for ridge, appended columns for trees):

| model | S0 row-random (leaky) | S1 site-grouped (honest) | inflation |
|---|---|---|---|
| ridge | 0.4497 | 0.4559 | **none** (S0 is lower) |
| gradient boosting | 0.5444 | 0.5168 | +0.028 |

So the inflation is real but modest, and only for a model with the capacity to
exploit it. A regularised linear model cannot memorise an individual site, so
leaking one buys it nothing at all.

The mechanism is measurable too. Row-leakage can only help if knowing a site's
score for one protein tells you its score for another, and it largely does not:

| site-level agreement | r |
|---|---|
| same site, same protein (replicates) | 0.757 |
| same site, MS2 vs PP7 | 0.294 |
| same site, MS2 vs Qβ | 0.340 |
| same site, PP7 vs Qβ | 0.388 |

Of 6,003 sites measured against all three proteins, only 312 bind more than one.
Specificity is high enough that a leaked row carries little information about its
twin. The warning is sound in general and worth obeying — we group by site
throughout — but on *this* dataset the penalty is ~0.03 for a tree model and zero
for a linear one. Reporting that honestly seemed better than repeating the warning.

## 3. The ablation ladder

Gradient boosting, pooled out-of-fold predictions, Pearson r on the clipped label.
Percentages are of the 0.757 ceiling.

| rung | information added | S1 site | S2 cluster | S3 edit-shell |
|---|---|---|---|---|
| L0 sequence | k-mers + one-hot (in-data) | 0.517 (68%) | 0.420 (55%) | 0.348 (46%) |
| **L1 structure** | **loop-anchored fold features** | **0.536 (71%)** | **0.473 (62%)** | **0.401 (53%)** |
| L2 ensemble | + ViennaRNA ensemble | 0.534 (71%) | 0.474 (63%) | 0.388 (51%) |

**L1 is the result.** Note where it pays: +0.019 in-distribution, but **+0.053 on
unseen sequence clusters and +0.053 on sites far from any wild type**. The brief
says the gap to the ceiling is widest exactly where generalisation is hardest;
loop-anchored structure closes a meaningful part of that gap, and almost none of
the easy part.

### Why loop-anchoring works

These sites are hairpins of 14–27 nt, and the positions that decide binding sit
far apart in sequence but adjacent in the fold. Indexing from the 5′ end makes a
19-nt and a 25-nt site incomparable. We index outwards from the hairpin loop
instead: 0 is loop interior, −1 is the pair nearest the loop, +1 its partner.
A base pair then holds a stable coordinate across sites of different length, and
base-pair identity by distance from the loop becomes one learnable feature rather
than something to be rediscovered at every offset.

### L2: a clean negative

ViennaRNA ensemble terms — ensemble free energy, ensemble diversity, positional
entropy, loop accessibility, and the Boltzmann probability of the designed
structure — add **nothing** (0.534 vs 0.536 on S1; slightly worse on S3). The
dataset already ships the MFE structure, and for designed hairpins this short and
this well-determined, the ensemble evidently carries no further information the
model can use.

### L3: an RNA language model does not rescue it either

We embedded every site with **RNA-FM** (frozen, via `multimolecule`), keeping both
a mean-pooled vector and loop-anchored slices of the per-residue states, reduced
to 128 principal components. Ridge, Pearson r:

| features | S1 site | S2 cluster |
|---|---|---|
| L0 sequence (reference) | 0.456 | 0.367 |
| L1 structure (reference) | 0.462 | 0.377 |
| RNA-FM alone | 0.414 | 0.335 |
| RNA-FM alone, in construct context | 0.420 | 0.345 |
| L1 + RNA-FM | 0.466 | 0.385 |
| L1 + RNA-FM, in construct context | 0.466 | 0.379 |

Two things worth stating plainly:

1. **RNA-FM embeddings alone are worse than k-mer counts** (0.414 vs 0.456).
   A 150M-parameter model pretrained on ncRNA carries less usable signal about
   this assay than counting 4-mers does.
2. **Native construct context does not help.** We expected it might: these sites
   are 14–27 nt, far shorter than the transcripts RNA-FM was trained on, so we
   embedded `prefix + aptamer + suffix` to move the input back toward the model's
   training distribution. It made no difference (0.466 vs 0.466 on S1, slightly
   worse on S2). The hypothesis was explicit in our plan and it was not supported.

Added to L1 under ridge, RNA-FM is worth about **+0.004**. Under gradient
boosting — the model carrying our headline numbers — it is **worse than neutral**:

| split | L1 structure | L1 + RNA-FM | delta |
|---|---|---|---|
| S1 site | 0.5358 | 0.5059 | **−0.030** |
| S2 cluster | 0.4731 | 0.4422 | **−0.031** |
| S3 edit-shell | 0.4007 | 0.3536 | **−0.047** |

128 dense components give the trees somewhere worse to split, and they take it.
RNA-FM alone under gradient boosting reaches 0.4385 on S1, against 0.5168 for
plain k-mers.

For comparison, loop-anchored structure — derived entirely from a dot-bracket
string already in the CSV — is worth **+0.053** on the same hard splits. The
cheapest external information beat the most expensive one by an order of
magnitude, and the expensive one was negative.

We are not claiming RNA language models are useless. We are claiming that on
14–27 nt designed hairpins, with a strong structural prior available for free, a
*frozen* RNA-FM does not earn its place. Fine-tuning end to end is the obvious
next test and we did not have the compute for it.

## 4. Cross-protein generalisation

Train on two coat proteins, predict the third. Gradient boosting, L2 features.

| protein representation | →MS2 | →PP7 | →Qβ | strict (unseen protein *and* site) |
|---|---|---|---|---|
| one-hot, appended | 0.400 | 0.485 | 0.506 | 0.385 |
| **none — RNA features only** | **0.405** | **0.488** | 0.493 | **0.390** |
| amino-acid descriptor | 0.331 | 0.424 | 0.451 | 0.295 |
| one-hot, interacted (ridge) | — | — | — | degenerate |

Three things:

1. **Dropping the protein entirely matches or beats keeping it.** Predicting an
   unseen coat protein at ~65% of ceiling is possible, but nothing here learns
   about proteins — it learns determinants shared by all three.
2. **An interacted one-hot cannot transfer at all.** Every column belonging to
   the held-out protein is identically zero in training, so the model emits a
   constant prediction. This is structural, not bad luck, and we report it as a
   degenerate result rather than a correlation of NaN.
3. **The amino-acid composition descriptor actively hurts** (−0.07 to −0.095).
   It also gets the biology backwards: by composition MS2 sits closer to PP7
   (0.166) than to Qβ (0.232), while actual sequence identity says the opposite
   (MS2–Qβ 0.293, MS2–PP7 0.202). MS2 and Qβ are the homologous pair.

With three proteins, no protein representation can be validated. We think that
is the finding, not a limitation we failed to work around.

## 5. What the model learned

In-silico mutagenesis: every base of 1,200 sites mutated to all three
alternatives with the fold held fixed, so the question is specifically whether
base *identity* at a position in the fold matters — not whether changing it
refolds the hairpin.

| protein | mean abs. delta, loop | stem | ratio |
|---|---|---|---|
| MS2 | 1.211 | 0.895 | 1.35 |
| PP7 | 1.155 | 0.890 | 1.30 |
| Qβ | 1.358 | 1.139 | 1.19 |

The loop is the single most sensitive position for MS2 and PP7, and sensitivity
decays with distance from it — the profile loop-anchored coordinates were built
to expose. Qβ differs, with a distinct peak at offset −8 (1.48) outranking its
loop, consistent with Katz et al.'s finding that each coat protein depends on
its own feature set.

**A methodological caveat we nearly published.** Our first pass reported offsets
−13 and −12 as the most important positions. They had six and nine mutants
respectively: only the longest hairpins reach that far from the loop, so without
a support floor the "top positions" were simply the smallest samples. The table
above and `scripts/run_attribution.py` now require ≥200 mutants per offset.

## 6. Design: orthogonal sites

The brief asks for sites binding one coat protein and not the other two, argued
from held-out evidence. Generating hairpins a model scores highly proves nothing,
so we first measured whether its orthogonality *calls* hold up on unseen sites.

| target | base rate | precision@50 | enrichment |
|---|---|---|---|
| MS2 | 1.7% | 6% | **3.6×** |
| PP7 | 5.1% | 14% | **2.8×** |
| Qβ | 10.1% | 10% | 1.0× |

Held-out S2 cluster fold; truly orthogonal = measured rscore > 3.5 on the target
and < 1.0 on both others. The model enriches orthogonal sites ~3× for MS2 and
PP7 and **not at all for Qβ**, which is promiscuous enough (17.6% binder rate)
that ranking adds nothing.

We then proposed 15 sites — 900 candidates from ViennaRNA inverse folding, kept
only where the MFE fold matches the intended structure, at least 6 edits from
anything measured and 8 edits from each other. They are in
`results/tables/designed_sites.csv`.

**What would falsify this.** Synthesise the top 50 per target. We predict ≥3× the
base rate bind their target and not the others for MS2 and PP7, and explicitly
predict **no better than chance for Qβ**. If MS2 and PP7 come back at base rate,
the ranking carries nothing and the design claim fails.

## 7. Round two: the expensive methods, and what survived

Round one produced two negative results, each with a falsifier attached. This
round spent the compute to test them. **Every falsifier held.**

### 7.1 A second RNA language model fails the same way

RibonanzaNet (`multimolecule/ribonanzanet`, chemical-mapping pretraining — a
different objective from RNA-FM's masked language modelling):

| split | L0 k-mers | **L1 structure** | RNA-FM alone | Ribonanza alone | L1+Ribonanza |
|---|---|---|---|---|---|
| S1 site | 0.5168 | **0.5358** | 0.4385 | 0.3331 | 0.5019 |
| S2 cluster | 0.4196 | **0.4731** | 0.3423 | 0.2293 | 0.4379 |
| S3 edit-shell | 0.3477 | **0.4007** | 0.2813 | 0.1703 | 0.3591 |

Two independent pretrained RNA models, two architectures, same verdict: both
lose to counting 4-mers alone, and both *subtract* when added to L1. The
negative result is not an RNA-FM artefact.

### 7.2 A base-pair graph neural network loses to the features

Nucleotides as nodes, backbone and base pairs as separate edge types, ~250k
parameters:

| split | GNN | GBM + L1 |
|---|---|---|
| S1 site | 0.4542 | **0.5358** |
| S2 cluster | 0.3719 | **0.4731** |
| S3 edit-shell | 0.3390 | **0.4007** |

Encoding the fold in the *model* loses to encoding it in the *features*, on
9,850 distinct sites. But it produced a better result than a win — a **dose
response on leakage**:

| model | capacity | S0 − S1 inflation |
|---|---|---|
| ridge | linear | −0.006 |
| gradient boosting | 400 trees | +0.028 |
| GNN | 250k params | **+0.035** |

Inflation rises monotonically with capacity, exactly as theory predicts, and
never becomes large. Our falsifier was "a higher-capacity model shows the large
inflation the row statistic predicts". It does not.

### 7.3 Richer structural features add nothing

Loop-anchored dinucleotides, bulge geometry per arm and depth, helix
decomposition, arm asymmetry (L1b), and a loop-aligned mismatch profile against
each wild type (L1c):

| | S1 site | S2 cluster | S3 edit-shell |
|---|---|---|---|
| L1 (first order) | **0.5358** | **0.4731** | 0.4007 |
| L1b | 0.5361 | 0.4689 | 0.4012 |
| L1c | 0.5373 | 0.4691 | 0.3987 |

The first-order loop-anchored encoding **saturates** the hand-crafted structural
signal. There is no more to extract this way.

### 7.4 Network guidance helps ranking, and collapses where it should

ZHMolGraph-style propagation along RNA-RNA similarity, computed per fold from
training labels only:

| split | Δ Pearson | Δ AUPRC |
|---|---|---|
| S0 row-random | −0.012 | **+0.016** |
| S1 site | −0.008 | **+0.013** |
| **S2 cluster** | **−0.041** | **−0.012** |

Two things. First, the trade-off is real and consistent: propagation sharpens
*who binds* while adding variance to the continuous estimate. We predicted it
would simply help, and that was wrong in an instructive way.

Second — and this is the point — the benefit **reverses on S2**, where the split
guarantees no training relative within 3 edits. Coverage confirms it directly:
83.1% of S1 test rows have a relative at ≤3 edits, and **0.0%** of S2 rows do.
That is an independent check that S2 means what it claims, and it is asserted in
`tests/test_harness.py`.

### 7.5 ESM-2 gets the protein geometry right and still destroys LOPO

ESM-2 recovers the homology that amino-acid composition inverted:

| pair | ESM-2 cosine | sequence identity |
|---|---|---|
| MS2–Qβ | 0.9897 | 0.293 |
| PP7–Qβ | 0.9712 | 0.241 |
| PP7–MS2 | 0.9625 | 0.202 |

Exact rank agreement. Used as features for leave-one-protein-out:

| | →MS2 | →PP7 | →Qβ |
|---|---|---|---|
| **no protein at all** | **0.405** | **0.486** | **0.490** |
| ESM-2 descriptor | 0.301 | **0.029** | 0.099 |

PP7 falls to 0.029 — essentially zero. A *better* protein representation makes
transfer dramatically *worse*, and the reason is structural rather than about
quality: with three proteins the embedding takes two distinct values in
training, trees split on them, and the held-out protein's vector lands outside
that range, where trees cannot extrapolate.

This is the sharpest form of the n=3 argument. The binding constraint is the
number of proteins, not how well they are encoded.

### 7.6 LightGBM, measured rather than assumed

An earlier draft claimed LightGBM and `HistGradientBoostingRegressor` were
"equivalent for this purpose" while running only the latter. Both now run:

| | S1 site | S2 cluster | wall clock |
|---|---|---|---|
| LightGBM | 0.5431 / auprc 0.217 | 0.4687 / auprc 0.159 | **7 s** |
| HistGradientBoosting | 0.5358 / auprc 0.211 | 0.4731 / auprc 0.169 | 62 s |

Within ±0.007 of each other, so the claim was true — but it is now measured. The
real difference is a **9× speedup**, which matters when an ablation sweep is
twenty minutes.

## 8. Is the improvement biologically real, or just a pattern?

The gain from loop-anchored structure is +0.053. That number alone does not say
whether the model learned biology or found a correlate. Four checks.

### The biology is in the data

The problem statement says loop and bulge mutations abolish binding while stem
changes that preserve pairing are tolerated. Measured directly, on variants
tested against the protein they were designed from:

| design family | % strong binders | median rscore |
|---|---|---|
| stem changed, **structure preserved**, GC preserved | **36.7%** | 1.92 |
| stem changed, structure preserved, GC not preserved | 25.7% | 1.20 |
| structure **not** preserved | 15.3–15.6% | ≈ −0.9 |
| **loop changed**, structure not preserved | **7.0%** | −1.27 |

A factor of 5 between breaking the stem while keeping the pairing and touching
the loop. The stated biology holds.

### The model reproduces it — but so does plain sequence

Out-of-fold on the cognate sites under a site split with ridge, the gap between
structure-preserved and not is +0.871 measured, and L0 and L1 both predict about
+0.93 — each recovering ~107% of it. On the S2 cluster split with gradient
boosting the same gap is +0.819 measured, with L0 at +0.945 (115%) and L1 at
+1.249 (152%), so the boosted model *overshoots* it.

Either way the conclusion is the same and it is the one that matters: **plain
sequence already captures this effect**, so it is not what L1 adds. We state both
numbers because they come from different models and different splits, and
quoting only the tidier one would be misleading.

### Where L1's gain actually lives — and it is the right place

Decomposing the gain on S2:

| perturbation | n | L0 | L1 | **gain** |
|---|---|---|---|---|
| structure **broken** | 1,207 | 0.422 | 0.511 | **+0.089** |
| structure preserved | 4,775 | 0.417 | 0.460 | +0.043 |

**The gain is about twice as large where the fold is broken.** When the structure
is preserved the fold equals the wild type's — it is *constant*, and carries
little the sequence does not. When the structure is broken the fold *varies*, and
knowing it matters. Fold features help where the fold changes; a statistical
artefact has no reason to localise there.

The ratio is model-dependent and we report it honestly: **2.1:1** for
HistGradientBoosting, **2.0:1** for LightGBM, **17:1** for ridge. The headline
numbers in this README are boosted, so **2:1 is the figure to defend**. Ridge's
extreme contrast comes from the opposite direction — a linear model can extract
almost nothing from a fold that never varies, so its preserved-structure gain is
near zero (+0.002) rather than merely smaller.

### What it buys at the bench

| sites synthesised | L0 | **L1** | chance |
|---|---|---|---|
| top 20 | 30% | **40%** | 12% |
| top 50 | 20% | **30%** | 12% |
| top 100 | 15% | **28%** | 12% |
| top 200 | 15% | **24%** | 12% |

All four metrics move together on S2 — Pearson +0.054, Spearman +0.039, AUPRC
+0.025, RMSE −0.215. AUPRC is the one that settles it: the gain is in surfacing
**true binders**, not in better-ordering the noise.

### The honest limit: ranking improved, calibration did not

Predicted standard deviation is 3.80 against **7.85** measured, and L1 barely
moves it (3.57 → 3.80). The model compresses the dynamic range by **52%**: it
orders families correctly (r = 0.92 between predicted and actual family means)
but pulls extremes toward the mean. It will never predict an rscore of 40.

So: **we improved ranking, not calibration.** That is what design needs, since
only the top of the ranking gets synthesised. It is not enough if the goal were
absolute affinity. The next move against compression would be a binder/non-binder
classification head alongside the regression — not more structural features,
which §7.3 shows are exhausted.

## 9. Full coverage, and a binder classifier

### 9.1 The complete grid

An audit of rung x split coverage found that `split_lopo_strict` (S5: unseen
protein **and** unseen site) was implemented and tested from the start but never
added to `all_splits()`. Every sweep silently skipped the hardest split. Fixed,
and the full grid now runs (LightGBM, Pearson r):

| split | L0 seq | L1 struct | L1b rich | L2 ens | L3 RNA-FM | L4 chem |
|---|---|---|---|---|---|---|
| S0 row-random | 0.5514 | 0.5664 | 0.5671 | 0.5648 | 0.5399 | 0.5483 |
| S1 site | 0.5227 | **0.5431** | 0.5436 | 0.5387 | 0.5081 | 0.5195 |
| S2 cluster | 0.4395 | **0.4687** | 0.4727 | 0.4698 | 0.4387 | 0.4532 |
| S3 edit-shell | 0.3655 | **0.4061** | 0.3984 | 0.4173 | 0.3763 | 0.3991 |
| S4 LOPO →MS2 | 0.3963 | 0.4073 | 0.4059 | 0.4028 | 0.3997 | 0.3963 |
| S4 LOPO →PP7 | 0.4796 | 0.4892 | 0.4846 | 0.4864 | 0.4882 | 0.4839 |
| S4 LOPO →Qβ | 0.4996 | 0.5076 | 0.5109 | 0.5043 | 0.5002 | 0.5047 |
| **S5 strict** | 0.3684 | 0.3813 | 0.3834 | 0.3843 | 0.3722 | 0.3734 |

**S5 is the honest ceiling on novelty.** With both the protein and the site
unseen, every rung lands at 0.37–0.38 — about **50% of the noise ceiling**,
against 71% on S1. That is what this model is worth against genuine novelty, and
no feature set we tried moves it.

L1b differs from L1 by between −0.008 and +0.004, with fully overlapping
confidence intervals (S1: L1 [0.530, 0.553], L1b [0.532, 0.553]). They are
**indistinguishable**. An earlier draft of this table read the sign of those
differences as "L1b wins on four splits"; that was reading noise, and §7.3's
conclusion stands — hand-crafted structural features are saturated.

### 9.2 Rank with a classifier, not a regressor

The regressor compresses the dynamic range by 52%. Since structural features are
exhausted, the remaining lever is the loss. A LightGBM classifier predicting
P(rscore > 3.5) directly:

| split | AUPRC regr. | AUPRC classif. | gain | P@100 regr. | P@100 classif. |
|---|---|---|---|---|---|
| S1 site | 0.2166 | **0.2973** | **+37%** | 65% | 61% |
| **S2 cluster** | 0.1592 | **0.2355** | **+48%** | 25% | **42%** |
| S3 edit-shell | 0.2157 | **0.2647** | +23% | 37% | 40% |
| S4 LOPO | 0.1356 | 0.1468 | +8% | 29% | 31% |
| S5 strict | 0.1391 | 0.1365 | −2% | 30% | 26% |

**On S2 — novel sequences, a designer's real situation — precision@100 goes from
25% to 42%** against an 11.7% base rate. Synthesise 100 constructs and get 42
binders instead of 25. That is the largest practical gain in the project, larger
than L1's contribution to AUPRC.

Two honest qualifications. The advantage **vanishes on S4/S5**: there the
bottleneck is not compression but the absence of any protein information to
transfer, and a classifier cannot fix a problem it does not address. And at very
small k on S1 the regressor still wins (P@20 85% vs 60%) — the classifier
improves the ranking overall, not necessarily its very top.

## 10. What we cut, and why

**Bridging to the Buenrostro 2014 in-vitro assay.** This was in our plan as the
highest-risk item, with a 20-minute timebox on obtaining the data. The paper
(PMC4414031) deposits only raw sequencing reads under SRA **SRP040276**; the
per-sequence Kd values for its 129,248 sequences are cited as Supplementary
Tables 2–3, which are not in the PMC supplementary listing. Recovering affinities
would mean re-running the authors' image-analysis pipeline on array images that
are not deposited. We cut it rather than fake a bridge, and the timebox is why
the rest of the work finished.

## 11. Repository

```
src/a51_rna_binding/
  data.py         loading, label clipping, replicate noise ceiling
  splits.py       S0–S5 split builders, greedy clustering, test pruning
  features.py     k-mers, loop-anchored structure, protein descriptors
  biophysics.py   ViennaRNA ensemble terms (L2)
  embed.py        frozen RNA-FM embeddings, pooled loop-anchored (L3)
  models.py       Gram-solved ridge, HistGradientBoosting
  evaluate.py     metrics, bootstrap CIs, ablation runner
  attribution.py  in-silico mutagenesis in loop coordinates
  design.py       orthogonality precision, inverse folding, diverse selection
scripts/          run_ablation.py, run_lopo.py, run_attribution.py, run_design.py,
                  compute_ensemble.py, compute_embeddings.py
results/tables/   every number quoted here, regenerated from a fixed seed
tests/            12 tests guarding the claims above
```

`tests/test_harness.py` is not decoration. It asserts that the clipped-label
replicate r reproduces 0.757, that no honest split shares a site across the
train/test boundary, that S2's "no relative within 3 edits" property actually
holds, that no leakage column reaches a feature matrix, and that greedy
clustering does not chain.

