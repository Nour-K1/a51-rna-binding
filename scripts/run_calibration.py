"""Two corrections to the design pipeline.

1. Calibration. The orthogonality score multiplies predicted binding
   probabilities, which is only meaningful if those probabilities mean what they
   say: among candidates assigned 0.13, about 13% should bind. Never checked.
   Measured here with a reliability curve, the Brier score and expected
   calibration error, against held-out labels.

2. Confidence-filtered selection. Folding energy per nucleotide is our strongest
   reliability indicator (rank correlation 0.31-0.38 with absolute error, and a
   30% error reduction at 30% coverage), yet candidate selection ignores it. If
   the model is unreliable on poorly folding sites, proposing them wastes
   synthesis. This tests whether restricting candidates to the better-folding
   fraction raises the measured orthogonality lift on held-out sites.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import (  # noqa: E402
    load_interactions, load_proteins, PROTEINS, BINDER_THRESHOLD,
)
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.models import lgbm_classifier_fit_predict, lgbm_fit_predict  # noqa: E402
from a51_rna_binding.evaluate import recall_at_k  # noqa: E402

OFF_THR = 1.0


def cross(frame):
    out = []
    for p in PROTEINS:
        f = frame.copy()
        f["rbp"] = p
        out.append(f)
    return pd.concat(out, ignore_index=True)


def reliability(labels, probs, n_bins=10):
    """Reliability table, Brier score and expected calibration error."""
    labels = np.asarray(labels, dtype=float)
    probs = np.asarray(probs, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows, ece = [], 0.0
    for i in range(n_bins):
        m = (probs >= edges[i]) & (probs < edges[i + 1] if i < n_bins - 1 else probs <= 1.0)
        if m.sum() == 0:
            continue
        pred, obs, n = probs[m].mean(), labels[m].mean(), int(m.sum())
        ece += n / len(probs) * abs(pred - obs)
        rows.append({"bin": f"{edges[i]:.1f}-{edges[i+1]:.1f}", "n": n,
                     "mean_predicted": round(pred, 4), "observed_rate": round(obs, 4),
                     "gap": round(obs - pred, 4)})
    brier = float(np.mean((probs - labels) ** 2))
    return pd.DataFrame(rows), brier, float(ece)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="S2_cluster")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--out", default="results/tables/calibration.csv")
    args = ap.parse_args()

    df = load_interactions()
    extra = {"rbp_table": load_proteins()}
    X, _ = R.build(df, "L1_structure", extra, protein_mode="columns")
    y, y_raw = df["y"].to_numpy(), df["y_raw"].to_numpy()
    binder, site = df["binder"].to_numpy(), df["site"].to_numpy()
    split = all_splits(df)[args.split]

    # ---------- 1. calibration on the natural held-out rows ----------
    print("=" * 70)
    print("1. IS THE CLASSIFIER CALIBRATED?")
    print("=" * 70)
    oof_p, oof_i = [], []
    for tr, te in split.folds:
        oof_p.append(lgbm_classifier_fit_predict()(X[tr], y_raw[tr], X[te], groups=site[tr]))
        oof_i.append(te)
    idx, probs = np.concatenate(oof_i), np.concatenate(oof_p)
    tab, brier, ece = reliability(binder[idx], probs)
    print(tab.to_string(index=False))
    print(f"\n  base rate {binder[idx].mean():.4f}   mean predicted {probs.mean():.4f}")
    print(f"  Brier score {brier:.4f}   expected calibration error {ece:.4f}")
    print("  A positive gap means the model under-predicts; negative means it over-predicts.")
    tab.to_csv(ROOT / args.out, index=False)

    # ---------- 2. does filtering by foldability improve selection? ----------
    print("\n" + "=" * 70)
    print("2. DOES CONFIDENCE-FILTERED SELECTION IMPROVE ORTHOGONALITY?")
    print("=" * 70)
    frames = []
    for fi, (tr, te) in enumerate(split.folds):
        sites = (df.iloc[te].drop_duplicates("site")
                   [["aptamer_rna", "structure", "mfe", "site", "site_length"]]
                   .reset_index(drop=True))
        if len(sites) < 20:
            continue
        cf = cross(sites)
        Xc, _ = R.build(cf, "L1_structure", extra, protein_mode="columns")
        cf["p"] = lgbm_classifier_fit_predict()(X[tr], y_raw[tr], Xc, groups=site[tr])
        frames.append(cf)
    cf = pd.concat(frames, ignore_index=True)

    P = cf.pivot_table(index="site", columns="rbp", values="p")
    geom = cf.drop_duplicates("site").set_index("site")[["mfe", "site_length"]]
    truth = df.pivot_table(index="site", columns="rbp", values="y_raw", aggfunc="mean")
    common = P.index.intersection(truth.dropna(subset=list(PROTEINS)).index)
    P, truth, geom = P.loc[common], truth.loc[common], geom.loc[common]
    fold_energy = (geom["mfe"] / geom["site_length"]).to_numpy()   # more negative = more stable

    print(f"  {len(common)} fully crossed held-out sites\n")
    print(f"{'target':<7}{'filter':<24}{'n cand':>8}{'pos':>5}{'recall@k':>10}{'lift':>8}")
    rows = []
    for t in PROTEINS:
        off = [p for p in PROTEINS if p != t]
        truly = ((truth[t] > BINDER_THRESHOLD) & (truth[off] < OFF_THR).all(axis=1)).to_numpy()
        score = (P[t] * (1 - P[off[0]]) * (1 - P[off[1]])).to_numpy()
        for label, frac in (("none", 1.0), ("most foldable 70%", 0.7),
                            ("most foldable 50%", 0.5), ("most foldable 30%", 0.3)):
            keep = np.argsort(fold_energy)[: max(args.k * 2, int(frac * len(common)))]
            r, base, npos = recall_at_k(truly[keep], score[keep], args.k)
            lift = r / base if base else float("nan")
            rows.append({"target": t, "filter": label, "n_candidates": len(keep),
                         "n_positive": npos, "recall_at_k": round(r, 4),
                         "random_recall": round(base, 4), "lift": round(lift, 2)})
            print(f"{t:<7}{label:<24}{len(keep):>8}{npos:>5}{r:>10.3f}{lift:>8.1f}x")
        print()

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/tables/design_confidence_filter.csv", index=False)
    print(f"wrote {ROOT}/results/tables/design_confidence_filter.csv")
    print("\nFiltering changes both the candidate pool and the number of positives in it, "
          "so lift (recall over random recall) is the comparable quantity, not recall alone.")


if __name__ == "__main__":
    main()
