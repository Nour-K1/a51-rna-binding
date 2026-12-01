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

## 7. What we cut, and why

**Bridging to the Buenrostro 2014 in-vitro assay.** This was in our plan as the
highest-risk item, with a 20-minute timebox on obtaining the data. The paper
(PMC4414031) deposits only raw sequencing reads under SRA **SRP040276**; the
per-sequence Kd values for its 129,248 sequences are cited as Supplementary
Tables 2–3, which are not in the PMC supplementary listing. Recovering affinities
would mean re-running the authors' image-analysis pipeline on array images that
are not deposited. We cut it rather than fake a bridge, and the timebox is why
the rest of the work finished.

## 8. Repository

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

