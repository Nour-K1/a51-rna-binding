# Superseded result tables

Kept for provenance, not for citation. Each was replaced after a verification
pass found a fault in how it was produced or reported. The faults, in order:

| File | Replaced by | Why |
|---|---|---|
| `designed_sites.csv` | `design_validated.csv` | scored by the untuned regressor, which later measured worst of three options at picking a top-k |
| `orthogonality_validation.csv` | `ortho_by_novelty.csv` | reported precision@k, which is capped at 0.08 when only 4 positives exist, so a perfect ranking looked weak |
| `design_v2.csv`, `orthogonality_v2.csv` | `ortho_by_novelty.csv` | single fold, 4–24 positives; Qβ moved between 0.8× and 1.6× on a refit |
| `orthogonality_v3.csv` | `orthogonality_pooled.csv` | single fold; superseded by the five-fold pooled estimate with bootstrap intervals |
| `design_final.csv` | `design_validated.csv` | four of fifteen candidates were proposed for a protein the model did not rank highest |
| `design_motif.csv`, `design_pp7.csv` | `design_validated.csv` | generated at 5–6 edits, a band whose lift interval [0.0, 6.0] includes chance |

The current design claim rests on `ortho_by_novelty.csv` (bootstrap intervals by
novelty band) and `design_validated.csv` (candidates generated inside the band
where the lift interval excludes chance).
