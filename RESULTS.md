# A51 | Evidence summary — benchmark track

**2 December 2026 · What worked, what did not, and how much we trust each result**

> **Scope.** This covers the benchmark/ablation track only: six splits, a calibrated
> noise ceiling, and a ladder of external information sources evaluated against it.
> It does **not** cover the parallel MLP / specificity-metric / foldability-confidence
> / PDB-contact work reported in the Day-2 research update; those are different
> experiments on a different metric and the numbers are not interchangeable with
> these. Where the two overlap (RibonanzaNet reactivity, MS2 held-out AUPRC) the
> findings agree.

---

## 1. What the experiments establish

| Experiment | Observed result | Interpretation | Confidence |
|---|---|---|---|
| Label clipping at −20 | Reproduces the published replicate r = 0.76 (raw gives 0.636) | Fixes the only transform under which our ceiling and theirs mean the same thing | **High** — exact reproduction of a published figure |
| Loop-anchored structure (L1) | +0.020 site, +0.029 cluster, +0.041 edit-shell over k-mers | The one source of gain found. Reproduces on a CNN, so not a tree artefact | **High** — two model families, four splits |
| Hyperparameter tuning | +0.019 mean, +0.045 on edit-shell | Larger than every external source combined | **High** — tuned on inner validation only, gain transferred to test |
| Row-leakage warning (S0 vs S1) | −0.006 ridge, +0.028 trees, +0.034 CNN, +0.035 GNN | Inflation rises with capacity but plateaus ~0.035; far from the catastrophe the 97% site-sharing implies | **High** — four model classes, with mechanism |
| Cross-protein agreement | 0.29–0.39 between proteins vs 0.757 within | Explains the above: a leaked row says little about its twin | **High** |
| ViennaRNA ensemble (L2) | −0.004 site, +0.011 cluster | No usable information beyond the shipped dot-bracket | **High** |
| RNA-FM, 13 layers swept | Best layer 4 = 0.434 vs 0.523 for 4-mer counts | Loses to counting 4-mers even at its best layer | **High** — layer choice controlled |
| RibonanzaNet embeddings | 0.333 alone, −0.035 added to L1 | Second RNA LM, same verdict. Not an RNA-FM artefact | **High** |
| RibonanzaNet reactivity | −0.024 site, −0.016 cluster | A *predicted* experimental quantity is not a measurement | **Medium** — its SS head is broken in this port |
| Thermodynamics as a model term | Optimal coefficient 0 on every split | log P(fold) correlates 0.07 with the label: the library was designed to fold | **High** — diagnostic is independent of the model |
| ESM-2 protein descriptor | PP7 LOPO falls 0.486 → 0.029 | Better representation, worse transfer. The binding constraint is n = 3 proteins | **High** |
| Network propagation (ZHMolGraph) | AUPRC +0.013 on S1, −0.012 on S2 | Helps only where close relatives exist; collapses where the split forbids them | **High** — coverage verified at 83.1% vs 0.0% |
| Feature pruning by support | Predictions bit-identical | Gradient boosting never splits on a zero-gain column | **High** — identical to 4 decimals |
| MS2 held out | AUPRC 0.078 vs prevalence 0.080 | The model does not transfer recognition rules to a new protein | **High** — agrees with the parallel track |

---

## 2. The ablation ladder

LightGBM, pooled out-of-fold Pearson r on the clipped label. Single implementation
throughout, so rows are directly comparable. Noise ceiling **r = 0.757**, 95% CI
[0.570, 0.867] from 55 replicate pairs.

| Split | L0 k-mers | **L1 structure** | L1b richer | L2 ensemble | L3 RNA-FM | L4 reactivity |
|---|---|---|---|---|---|---|
| S0 row-random *(leaky control)* | 0.5514 | **0.5664** | 0.5671 | 0.5648 | 0.5399 | 0.5483 |
| S1 site | 0.5227 | **0.5431** | 0.5436 | 0.5387 | 0.5081 | 0.5195 |
| S2 cluster | 0.4395 | **0.4687** | 0.4727 | 0.4698 | 0.4387 | 0.4532 |
| S3 edit-shell | 0.3655 | **0.4061** | 0.3984 | 0.4173 | 0.3763 | 0.3991 |
| S4 LOPO → MS2 | 0.3963 | 0.4073 | 0.4059 | 0.4028 | 0.3997 | 0.3963 |
| S4 LOPO → PP7 | 0.4796 | 0.4892 | 0.4846 | 0.4864 | 0.4882 | 0.4839 |
| S4 LOPO → Qβ | 0.4996 | 0.5076 | 0.5109 | 0.5043 | 0.5002 | 0.5047 |
| S5 LOPO-strict | 0.3684 | 0.3813 | 0.3834 | 0.3843 | 0.3722 | 0.3734 |

Binder average precision on the same runs (random baseline ≈ 0.12):

| Split | L0 | **L1** | L2 | L3 | L4 |
|---|---|---|---|---|---|
| S1 site | 0.2117 | **0.2166** | 0.2154 | 0.1913 | 0.2006 |
| S2 cluster | 0.1414 | **0.1592** | 0.1547 | 0.1339 | 0.1432 |
| S3 edit-shell | 0.1979 | **0.2157** | 0.1974 | 0.1524 | 0.1830 |
| S5 strict | 0.1402 | 0.1391 | 0.1391 | 0.1341 | 0.1381 |

**Reading.** Only L1 improves on L0 consistently, and only on splits S0–S3. Nothing
improves S5. Every external rung (L2, L3, L4) is flat or negative.

---

## 3. Hyperparameter tuning

Searched on S1 fold-0 **training rows only**, with a site-grouped inner validation.
The chosen configuration was frozen before any test evaluation and not revisited.

| Split | defaults | tuned | tuned + 5 seeds |
|---|---|---|---|
| S1 site | 0.5386 | 0.5480 | **0.5509** |
| S2 cluster | 0.4627 | 0.4873 | **0.4903** |
| S3 edit-shell | 0.3847 | 0.4230 | **0.4296** |
| S4 LOPO | 0.4046 | 0.4057 | 0.4060 |
| S5 strict | 0.3839 | 0.3899 | 0.3929 |

Chosen: `num_leaves 63, lr 0.02, min_child_samples 40, feature_fraction 0.4,
bagging_fraction 0.8, lambda_l2 5.0, n_estimators 1200`. Heavily regularised, which
is why it pays most out of distribution.

**Caveat.** `feature_fraction = 0.4` is not noise filtering — explicit pruning of the
same columns changes nothing. It decorrelates the ensemble.

---

## 4. Architectures

All on identical folds and label. **None except LightGBM was tuned**, so the gap is
partly tuned-versus-untuned and should be quoted as such.

| Model | S1 site | S2 cluster | S3 edit-shell | Capacity |
|---|---|---|---|---|
| **LightGBM + L1 (untuned)** | **0.5431** | **0.4687** | **0.4061** | 600 trees |
| CNN + structure | 0.4817 | 0.4103 | 0.3418 | 212k params |
| CNN sequence only *(Katz-style baseline)* | 0.4682 | 0.3901 | 0.2742 | 212k params |
| GNN over base pairs | 0.4542 | 0.3719 | 0.3390 | 250k params |
| Ridge + L1 | 0.4623 | 0.3774 | 0.3128 | linear |

**Fair gain over the deep-net baseline (nothing tuned): +0.075 / +0.079 / +0.132.**

The structure effect reproduces on the CNN — +0.014 site, +0.020 cluster, **+0.068
edit-shell** — on an architecture sharing nothing with trees. This is the strongest
evidence the gain is physical rather than a property of one model class.

---

## 5. Is the gain biological?

| Perturbation | n | L0 | L1 | gain |
|---|---|---|---|---|
| structure **broken** | 1,207 | 0.422 | 0.511 | **+0.089** |
| structure preserved | 4,775 | 0.417 | 0.460 | +0.043 |

The gain is ~2× larger where the fold actually varies. When structure is preserved
the fold equals the wild type's and carries little the sequence does not.

*Model-dependence, stated honestly:* the ratio is 2.1:1 for HistGradientBoosting,
2.0:1 for LightGBM, 17:1 for ridge. **2:1 is the number to defend**, since the
headline numbers are boosted.

The design families confirm the stated biology independently: 36.7% binders when
pairing is preserved versus 7.0% when the loop is touched.

**At the bench** (S2, novel sites, 12% base rate): top-100 precision 15% with
sequence alone, **28% with structure**.

---

## 6. Confidence and known limits

| Limit | Measurement | Consequence |
|---|---|---|
| Dynamic range compression | predicted sd 3.80 vs measured 7.85 (**52%**) | Ranking improved, calibration not. Usable for design, not for absolute affinity |
| Weak binder ranking | AUPRC 0.217 at a 0.123 base rate | A dedicated classifier reaches 0.297 (+0.08) |
| S5 resists everything | 0.38–0.39 across all rungs and interventions | Unseen protein **and** unseen site is the wall of this dataset |
| Noise ceiling is thin | 55 replicate pairs, CI [0.570, 0.867] | Prefer relative deltas to absolute "% of ceiling" |
| Untuned competitors | only LightGBM was tuned | Architecture comparison is partly a tuning comparison |
| Suffix field | correlates 0.151 with the label | **Deliberately excluded** — a design batch effect, not biology |

### Design, validated on held-out sites

S2 fold 0, "truly orthogonal" = rscore > 3.5 on target and < 1.0 on both others.
Scoring orthogonality as a product of binding probabilities rather than a margin
between regressed rscores:

| Target | base rate | margin P@50 | product P@50 | enrichment |
|---|---|---|---|---|
| MS2 | 0.017 | 0.060 | **0.080** | 4.7× |
| PP7 | 0.051 | 0.120 | **0.140** | 2.7× |
| Qβ | 0.101 | 0.140 | **0.160** | 1.6× |

**Falsifier.** Synthesise the top 50 per target: we predict ≥3× base rate for MS2 and
PP7, and explicitly **no better than chance for Qβ**. 15 proposed sites are in
`results/tables/design_v2.csv`, each ≥6 edits from anything measured and ≥8 edits
from each other.

---

## 7. Provenance

Commits `b3cf476 → d403a40`. 13 tests in `tests/test_harness.py` assert the
load-bearing claims: the clipped replicate r reproduces 0.757, no honest split
shares a site, S2's "no relative within 3 edits" holds (verified independently by
label propagation at 0.0% coverage), no leakage column reaches a feature matrix,
and greedy clustering does not chain.

Every number here regenerates from `scripts/` at a fixed seed. Splits are grouped by
site throughout; S2 additionally prunes any test site with a training relative
within 3 edits, which costs about three quarters of each test fold and is the price
of the guarantee.

**Three published numbers were corrected after an audit** (gain localisation 17:1 →
2:1, compression 43% → 52%, effect-capture 107% → 115/152%). All three came from
quoting a ridge-based analysis beside gradient-boosted headline numbers.
