# Learning RNA–protein interactions beyond a single assay

[![tests](https://github.com/Nour-K1/a51-rna-binding/actions/workflows/tests.yml/badge.svg)](https://github.com/Nour-K1/a51-rna-binding/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/github/license/Nour-K1/a51-rna-binding?color=blue)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](requirements.txt)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](NOTICE)
[![Technical report](https://img.shields.io/badge/report-PDF-b31b1b.svg)](A51_Benchmark_Report.pdf)

A51 Hackathon, 1–2 December 2026. Dataset: Katz et al., *Nat Commun* 12:1576 (2021), CC BY 4.0.

> **The question.** Can function prediction on this assay be improved by bringing in
> information from outside it?
>
> **The answer.** We beat a deep-network baseline by **+0.068 to +0.141**. None of the
> six external sources we tested contributes any of it. The gain comes from secondary
> structure already shipped in the CSV — specifically twelve descriptors of hairpin
> shape — plus hyperparameter tuning.

---

## The thread

Each step below states a claim, the script that produces it, and the table holding
the numbers. Everything regenerates at a fixed seed.

| # | Step | Claim | Script | Table |
|---|---|---|---|---|
| 1 | **Calibrate the label** | Clipping at −20 reproduces the published r = 0.76 replicate ceiling; clipping harder scores better and means less | `data.py`, `make_story_tables.py` | `label_calibration.csv` |
| 2 | **Build honest splits** | Six splits; S2's 3-edit separation verified at 0.0% vs 84.2% on S1 | `splits.py`, `make_story_tables.py` | `split_coverage.csv`, `clustering.csv` |
| 2b | **Measure the leak** | Inflation rises with capacity and plateaus near 0.035, because the proteins agree far less than replicates do | `make_story_tables.py` | `leakage_by_capacity.csv`, `cross_protein.csv`, `promiscuity.csv` |
| 3 | **Ablation ladder** | Only structure helps; four external rungs are flat or negative | `run_ablation.py` | `ablation_full_lgbm.csv` |
| 3b | **Which structure** | Twelve aggregate shape descriptors, not the positional encoding | `run_feature_families.py`, `run_scalar_ablation.py` | `feature_families.csv`, `scalar_ablation.csv` |
| 4 | **RNA language models** | All 13 RNA-FM layers lose to counting 4-mers | `sweep_rnafm_layers.py` | `rnafm_layers.csv` |
| 5 | **RibonanzaNet** | Neither its hidden states nor its reactivity heads help | `compute_chemical.py` | `ablation_ribonanza.csv`, `ablation_chemical.csv` |
| 6 | **Thermodynamics as a model term** | No coefficient beats 0 by more than noise: the library was designed to fold | `run_thermo_term.py` | `thermo_term.csv` |
| 7 | **Protein side** | ESM-2 has the geometry right and still destroys transfer | `run_lopo.py`, `run_network_guided.py` | `lopo.csv`, `network_guided.csv` |
| 8 | **Architectures** | Trees beat CNN, GNN and MLP on correlation, on matched folds | `run_cnn.py`, `run_gnn.py`, `run_mlp.py` | `cnn_*.csv`, `gnn.csv`, `mlp.csv`, `matched_folds_lgbm.csv` |
| 9 | **Tuning** | Worth more than all six external sources combined | `tune_gbm.py` | `tuned_eval.csv` |
| 9b | **Is it physical?** | The gain concentrates where the mutation changed the fold, and the biology is in the raw rates | `make_story_tables.py` | `localisation.csv`, `design_family_binders.csv` |
| 10 | **What it learned** | Loop dominates; each protein has its own profile; we gain specificity over the baseline, not just overall r | `run_attribution.py`, `run_specificity.py`, `run_specificity_baseline.py` | `attribution_*.csv`, `specificity.csv`, `specificity_baseline.csv` |
| 11 | **Where to trust it** | Folding energy predicts error; retaining 30% cuts error by 30% | `run_confidence.py`, `run_calibration.py` | `confidence*.csv`, `calibration.csv` |
| 11b | **Objective and scope** | A classifier beats the regressor at binder ranking; per-protein models add AUPRC; pruning features changes nothing | `run_classifier.py`, `run_per_protein.py`, `run_feature_pruning.py` | `classifier.csv`, `per_protein.csv`, `feature_pruning.csv` |
| 12 | **Design** | Validated orthogonality calls, then candidates inside the validated band; foldability guides trust, not selection | `run_ortho_by_novelty.py`, `run_design_motif.py` | `ortho_by_novelty.csv`, `design_validated.csv`, `design_confidence_filter.csv` |

---

## 1. The label and the ceiling

`rscore` has a tail to −249; below roughly zero the reporter is simply unrepressed and
magnitude stops meaning much, yet those values dominate a squared loss. Katz et al.
report replicate agreement of r = 0.76, and reproducing it fixes the transform:

| treatment | replicate agreement (n = 55) |
|---|---|
| raw | 0.636 |
| **clip at −20** | **0.757** |
| clip at −10 | 0.822 |
| signed log1p | 0.692 |

Ceiling **r = 0.757, 95% CI [0.570, 0.867]**. The interval is wide because only 55
replicate pairs exist, so relative differences are better supported than absolute
percentages of ceiling.

## 2. The splits

97% of rows share an RNA site with another row. All splits group by site.

| Split | Question |
|---|---|
| S0 row-random | none — a leakage control, reported to measure the inflation |
| S1 site | an unmeasured site, known protein |
| S2 cluster | a site with no relative within 3 edits anywhere in training |
| S3 edit-shell | train ≤6 edits from a wild type, test ≥10 |
| S4 LOPO | an unseen coat protein |
| S5 LOPO-strict | an unseen protein *and* an unseen site |

Single linkage is unusable here — a dense mutational scan chains 83.5% of sites into
one cluster — so clustering is greedy-centroid (3,588 clusters, largest 3.1%), then
every test row whose site has a training relative within 3 edits is pruned. Verified
independently with a neighbour lookup rather than with the code that built the splits:
a close relative exists for 98.5% of S0 rows, 84.2% of S1 rows, and **0.0%** of S2 and
S3 rows.

## 3. The ablation ladder

LightGBM, pooled out-of-fold Pearson r, one implementation throughout.

| Split | L0 k-mers | **L1 structure** | L2 ensemble | L3 RNA-FM | L4 reactivity |
|---|---|---|---|---|---|
| S1 site | 0.5232 | **0.5425** | 0.5358 | 0.5073 | 0.5216 |
| S2 cluster | 0.4370 | **0.4701** | 0.4728 | 0.4355 | 0.4490 |
| S3 edit-shell | 0.3725 | **0.4150** | 0.4200 | 0.3820 | 0.4033 |
| S5 strict | 0.3642 | **0.3821** | 0.3811 | 0.3661 | 0.3750 |

Gain from L1 over L0: **+0.019 in distribution, +0.033 and +0.043 on the two hardest
splits.**

### Which part of the structure carries it

Feature importance would be misleading here — a one-hot column, a k-mer count and a
base-pair identity all encode the same nucleotide, and importance divides credit
between correlated inputs arbitrarily. Each family was removed from the full model in
turn instead:

| Family removed | n | S1 | S2 | S3 | loss |
|---|---|---|---|---|---|
| nothing (full L1) | — | 0.5425 | 0.4701 | 0.4150 | — |
| loop-anchored stem identity | 96 | 0.5404 | 0.4725 | 0.4240 | 0.002 / −0.002 / −0.009 |
| loop interior identity | 48 | 0.5374 | 0.4733 | 0.4063 | 0.005 / −0.003 / 0.009 |
| base-pair identity by depth | 84 | 0.5390 | 0.4715 | 0.4047 | 0.004 / −0.001 / 0.010 |
| **hairpin geometry scalars** | **12** | **0.5266** | **0.4406** | **0.3737** | **0.016 / 0.030 / 0.041** |
| all structure (back to L0) | 240 | 0.5232 | 0.4370 | 0.3725 | 0.019 / 0.033 / 0.043 |

**Twelve scalars account for nearly all of it.** Removing them costs 0.016 / 0.030 /
0.041, against 0.019 / 0.033 / 0.043 for the entire 240-column structural block. The
228 positional columns cost 0.002 to 0.010, and on two splits removing them helps
slightly.

No single scalar dominates: the largest individual loss is 0.006 on average (folding
energy per nucleotide 0.0063, loop cytosine count 0.0058, GC fraction 0.0046,
base-pair count 0.0039) against 0.029 for all twelve. They are individually redundant
and collectively decisive — each encodes an overlapping facet of hairpin shape, so the
others absorb any one loss.

This corrects an earlier reading of our own result. Loop-anchored indexing was
presented as the central idea; the ablation places the gain in aggregate geometry —
how tightly the hairpin folds, how many pairs it makes, what sits in the loop. It is
also the more coherent reading, since it explains why ViennaRNA ensemble terms added
nothing: folding energy per nucleotide already carried that information.

## 4. Six external sources, none of which helps

| Source | Configuration | Result |
|---|---|---|
| ViennaRNA ensemble | partition function, diversity, entropy, fold probability | −0.004 / +0.011 |
| RNA-FM | **all 13 layers swept**; bare and construct context | best layer 0.434 vs 0.523 for k-mers |
| RibonanzaNet embeddings | 11.4M-parameter chemical-mapping model | 0.333 alone, −0.035 added |
| RibonanzaNet reactivity | its own DMS and 2A3 prediction heads | −0.024 / −0.016 |
| Thermodynamics as a model term | label offset by c·log P(fold) | best c within 0.002 of c = 0; c ≥ 1 clearly hurts |
| ESM-2 protein embedding | mean-pooled residue states | PP7 transfer 0.479 → **0.000** |

Two of these have clean explanations. `log P(fold)` correlates **0.07** with the label
because the library was *designed* to fold correctly, so the folding factor is nearly
constant. And ESM-2 recovers the protein relationships exactly (MS2–Qβ 0.9897 >
PP7–Qβ 0.9712 > PP7–MS2 0.9625, matching sequence identity) yet still destroys
transfer, because with three proteins the held-out embedding lands outside the two
values seen in training.

## 5. Architectures and tuning

| Model | S1 | S2 | S3 | tuned |
|---|---|---|---|---|
| **LightGBM + L1** | **0.5425** | **0.4701** | **0.4150** | no |
| CNN + structure | 0.4817 | 0.4103 | 0.3418 | no |
| CNN sequence only *(the published approach)* | 0.4682 | 0.3901 | 0.2742 | no |
| GNN over base pairs | 0.4542 | 0.3719 | 0.3390 | no |
| MLP 1024-512 multi-head | 0.5155 | 0.4482 | 0.3518 | no |

The CNN and GNN rows above pool the first three of five site-grouped folds, because
`run_cnn.py` and `run_gnn.py` default to `--max-folds 3`; the tree rows pool all five.
Re-scoring the trees on exactly those three folds (`matched_folds_lgbm.csv`) gives
0.5363 / 0.4625 / 0.4150, so the comparison below is a difference on identical rows:

**Fair margin over the deep-net baseline, nothing tuned: +0.068 / +0.072 / +0.141.**

Tuning then adds **+0.019 on average and +0.045 on the hardest split** — more than all
six external sources combined. Searched on S1 fold-0 training rows only, with a
site-grouped inner validation, and frozen before any test evaluation.

Row-leakage, measured across model classes: −0.003 ridge, +0.022 trees, +0.034 CNN,
+0.035 GNN. Inflation rises with capacity and plateaus near 0.035 — far short of what
the 97% site-sharing statistic suggests, because site-level agreement *between*
proteins is only 0.29–0.39 against 0.757 within, and of 6,003 sites measured against
all three proteins only 312 bind more than one.

## 6. Is the gain biological?

| Perturbation | n | L0 | L1 | gain |
|---|---|---|---|---|
| fold disrupted by the mutation | 941 | 0.3667 | 0.4499 | **+0.083** |
| fold preserved (equals the wild type's) | 4,775 | 0.4385 | 0.4587 | +0.020 |

Fold features help several times more where the fold actually varies. We defend the two
absolute gains rather than their ratio: 266 of these 5,982 rows are wild types,
controls and literature sites carrying no pairing annotation, and the ratio moves
between 2.1× and 4.1× depending on whether they are excluded (as here) or assigned to
a group. The direction and rough size hold under every choice. The effect also
reproduces on the CNN (+0.014 / +0.020 / +0.068 across S1/S2/S3), an architecture
sharing nothing with trees.

The data carry the stated biology: **36.7%** of variants bind when the stem is altered
but pairing and GC are preserved, **25.7%** when GC is not preserved, **15.4%** when
pairing is broken, and **10.4%** when the loop is altered. In-silico
mutagenesis recovers it without being told — loop/stem sensitivity ratio 1.40 (MS2),
1.26 (PP7), 1.22 (Qβ), decaying with distance from the loop. Outside the loop the
proteins differ: MS2 peaks at offset −3, while PP7 and Qβ both peak at −8.

**Specificity** (correlation after removing each RNA's mean response) is **0.281** for
the boosted model against **0.200** for the published CNN on the same three folds
(`specificity_baseline.csv`), and **0.010** for a ridge given only a per-protein
offset — which must score zero by construction, since centring removes exactly what
the one-hot adds, and does. The overall correlation is therefore not merely shared
bindability.

## 7. Objective, scope, and where the model can be trusted

The regressor compresses the dynamic range by 52%, which costs it on the question a
bench scientist asks. A classifier trained on the same features to predict
P(rscore > 3.5) reaches **AUPRC 0.302** against the regressor's 0.217 on S1, and
0.256 against 0.157 on S2 (`classifier.csv`). Fitting one model per protein leaves
correlation unchanged and adds 0.029 AUPRC on S1 and 0.028 on S2, but only 0.006 on
S3 — the split where a per-protein model has least training data to work with
(`per_protein.csv`). Explicitly
pruning the 44 lowest-support feature columns leaves predictions numerically
identical, because gradient boosting never splits on a zero-gain column
(`feature_pruning.csv`).


| Indicator | S1 | S2 | S3 |
|---|---|---|---|
| **folding energy per nt** | **0.309** | **0.382** | **0.352** |
| model disagreement across seeds | 0.290 | 0.307 | 0.268 |
| sequence novelty | −0.020 | +0.012 | −0.022 |

Rank correlation with absolute error. Retaining the most confident 30% cuts mean error
from 5.09 to **3.57**. The binder classifier is well calibrated (Brier 0.098, expected
calibration error 0.010 at a 0.118 base rate).

## 8. Design

Orthogonality calls were validated on held-out sites **before** any sequence was
proposed, stratified by distance to the nearest measured site, with bootstrap
intervals:

| Target | 1–2 edits | **3–4 edits** | 5–6 edits |
|---|---|---|---|
| MS2 | 2.5× [0.0, 10.1] | **3.8× [1.3, 6.4]** | 0.0× [0.0, 0.0] |
| PP7 | 2.2× [0.6, 4.0] | **3.9× [2.2, 5.5]** | 2.5× [0.0, 6.0] |
| Qβ | 2.7× [1.4, 4.5] | 0.9× [0.3, 1.7] | 1.6× [0.0, 3.2] |

Only three cells exclude chance. Candidates are therefore generated **inside the 3–4
edit band**, for MS2 and PP7 only; Qβ is unsupported beyond near-duplicates and no Qβ
candidates are proposed.

Generation seeds from the recognition motif — the loop and bulged positions held at
wild-type identity, stems randomised, fold repaired by inverse folding — because blind
inverse folding yielded 1 usable MS2 candidate in 1500. Two controls:

- **Searcher/judge on disjoint site halves.** Hill climbing inflates its own model's
  score 2–3×. Under an independent judge, MS2 reaches 0.175 against 0.075 for
  unoptimised seeds (2.3×) and PP7 0.261 against 0.099 (2.6×).
- **Run stability.** Three runs share no sequences. The *procedure* is reproducible;
  the specific sequences are draws from a pool and are presented as examples.

Candidates are deliberately **not** filtered by predicted foldability
(`design_confidence_filter.csv`). Doing so destroys the selection: orthogonal binders
are over-represented among *less* stable sites, because bulges destabilise stems and
bulges are what these proteins read, so filtering MS2 candidates on stability takes
enrichment from 6.5× to 0.0×. Foldability is used to say where the model is reliable
(§7), not to choose what to synthesise.

**Falsifier.** Synthesise the top 50 per target from this procedure. We predict ≥2× the
base rate binding the target and neither off-target, for MS2 and PP7. For Qβ we predict
no enrichment above chance.

## 9. Scope and limits

**What the numbers claim.** The model is a ranker, not a calibrated predictor: its
predicted standard deviation is 3.80 against 7.85 measured, so it orders sites
correctly while pulling extremes toward the mean. That is what design needs, since only
the top of a ranking gets synthesised, and it is not enough if the goal were an
absolute rscore. Every result above is a ranking claim. The architecture margin in §5
is quoted between untuned models on both sides; the effect of tuning is reported
separately.

**Where the data runs out.** Four limits are properties of this dataset rather than of
the method, and no model removes them:

| Limit | Why it cannot be resolved here |
|---|---|
| Noise ceiling, 95% CI [0.570, 0.867] | only 55 replicate pairs exist; prefer relative deltas to percent-of-ceiling |
| Orthogonality unverifiable past ~4 edits | measured sites lie at most ~10 edits apart, and bands past 4 hold too few positives to carry an interval |
| S5 at 0.38–0.39 across every rung | an unseen protein *and* an unseen site is the wall of this library |
| Cross-assay comparison | Buenrostro 2014 deposits raw reads only (SRA SRP040276); per-sequence affinities would need the authors' image pipeline on undeposited images |

**One test not completed.** End-to-end fine-tuning of RNA-FM was attempted five times
(`run_finetune.py`) and never finished on this hardware. It is the falsifier we
attached to our own strongest negative result, so it is stated rather than quietly
dropped: the RNA-FM negative rests on frozen embeddings across all 13 layers, which is
a different experiment from training the encoder.

**One external tool at fault.** RibonanzaNet's secondary-structure head, in the
unofficial port used here, gives 0.2% exact-partner agreement with the dot-bracket.
Those columns were removed and the reactivity rung re-evaluated without them; the
result was unchanged.

## Reproducing

```bash
uv venv --python 3.11 && uv pip install -r requirements.txt
./scripts/fix_lightgbm_openmp.sh          # Apple Silicon only, see METHODS.md
.venv/bin/python scripts/compute_ensemble.py
.venv/bin/python scripts/compute_embeddings.py
.venv/bin/python scripts/compute_chemical.py
# the ablation ladder, and the two variants cited separately. --out matters:
# without it every run writes to results/tables/ablation.csv
.venv/bin/python scripts/run_ablation.py --models lgbm \
    --rungs L0_sequence L1_structure L1b_structure_plus L2_ensemble L3_rnalm L4_chemical \
    --out results/tables/ablation_full_lgbm.csv
.venv/bin/python scripts/run_ablation.py --models lgbm \
    --rungs L3_rnalm L3_rnalm_only --rnalm-cache cache/ribonanzanet.npz \
    --out results/tables/ablation_ribonanza.csv
.venv/bin/python scripts/run_ablation.py --models lgbm \
    --rungs L1_structure L4_chemical L4_chemical_only L4_full \
    --out results/tables/ablation_chemical.csv

# the deep baselines (slow; --max-folds 3 by default, which is why the
# like-for-like comparison uses matched_folds_lgbm.csv)
.venv/bin/python scripts/run_cnn.py --no-structure --out results/tables/cnn_sequence.csv
.venv/bin/python scripts/run_cnn.py --out results/tables/cnn_structure.csv

.venv/bin/python scripts/make_story_tables.py          # the tables behind sections 1, 2 and 6
.venv/bin/python scripts/run_specificity_baseline.py   # CNN specificity, on matched folds
.venv/bin/python scripts/run_feature_pruning.py        # does dropping dead columns change anything
.venv/bin/python scripts/run_scalar_ablation.py        # leave-one-out over the twelve descriptors
.venv/bin/python -m pytest tests/ -q      # 13 tests
.venv/bin/python scripts/make_report.py   # regenerates the PDF from the tables
```

`tests/test_harness.py` asserts the load-bearing properties: the clipped replicate r
reproduces 0.757; no honest split shares a site; S2's three-edit separation holds; no
excluded column reaches a feature matrix; greedy clustering does not chain.

Dependencies are pinned in [requirements.txt](requirements.txt) to the versions these
results were produced with, on Python 3.11.9.

Technical detail is in [METHODS.md](METHODS.md); the formal report is
[A51_Benchmark_Report.pdf](A51_Benchmark_Report.pdf).

## Licence

Code, documentation and result tables: MIT, see [LICENSE](LICENSE).

The dataset in `data/` is not ours. It is from Katz et al. (2021) and stays under
CC BY 4.0, so reuse must keep that attribution — the terms and the full citation are in
[NOTICE](NOTICE).
