"""Rank-average the regressor and the binder classifier.

They fail differently, and we measured how: the regressor is sharper at the very
top of S1 and S3 (P@20 of 0.85 vs 0.60 on S1), while the classifier is far better
across the whole ranking (AUPRC +0.08) and at the top of S2, which is the split
that matches the real design situation.

Averaging *ranks* rather than scores is what makes this legitimate: a predicted
rscore and a predicted probability live on different scales and averaging them
directly would be meaningless.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, load_proteins, noise_ceiling  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.models import lgbm_fit_predict, lgbm_classifier_fit_predict  # noqa: E402
from a51_rna_binding.evaluate import auprc, pearson  # noqa: E402


def pk(binder, score, k):
    k = min(k, len(score))
    return float(binder[np.argsort(-score)[:k]].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="L1_structure")
    ap.add_argument("--splits", nargs="*",
                    default=["S1_site", "S2_cluster", "S3_edit_shell", "S4_lopo"])
    ap.add_argument("--weight", type=float, default=0.5,
                    help="weight on the classifier rank (0=regressor only, 1=classifier only)")
    ap.add_argument("--out", default="results/tables/ensemble.csv")
    args = ap.parse_args()

    df = load_interactions()
    ceil = noise_ceiling(df).pearson
    X, _ = R.build(df, args.rung, {"rbp_table": load_proteins()}, protein_mode="columns")
    y, y_raw = df["y"].to_numpy(), df["y_raw"].to_numpy()
    binder = df["binder"].to_numpy()
    splits = all_splits(df)

    print(f"rung={args.rung}  ceiling={ceil:.3f}  classifier weight={args.weight}\n")
    print(f"{'split':<17}{'model':<13}{'AUPRC':>8}{'P@20':>7}{'P@50':>7}{'r':>8}")
    rows = []
    for sname in args.splits:
        split = splits[sname]
        t = time.time()
        reg_p, clf_p, idxs = [], [], []
        for tr, te in split.folds:
            reg_p.append(lgbm_fit_predict()(X[tr], y[tr], X[te]))
            clf_p.append(lgbm_classifier_fit_predict()(X[tr], y_raw[tr], X[te]))
            idxs.append(te)
        idx = np.concatenate(idxs)
        reg = np.concatenate(reg_p)
        clf = np.concatenate(clf_p)
        # ranks, normalised to [0,1] so the two scales become comparable
        rr = pd.Series(reg).rank(pct=True).to_numpy()
        rc = pd.Series(clf).rank(pct=True).to_numpy()
        ens = (1 - args.weight) * rr + args.weight * rc
        b = binder[idx]

        for label, score in (("regressor", reg), ("classifier", clf), ("ensemble", ens)):
            rec = {"split": sname, "model": label, "auprc": round(auprc(b, score), 4),
                   "p_at_20": round(pk(b, score, 20), 3), "p_at_50": round(pk(b, score, 50), 3),
                   "pearson": round(pearson(y[idx], score), 4), "n": len(idx)}
            rows.append(rec)
            print(f"{sname:<17}{label:<13}{rec['auprc']:>8.4f}{rec['p_at_20']:>7.2f}"
                  f"{rec['p_at_50']:>7.2f}{rec['pearson']:>8.4f}")
        print(f"{'':<17}{'':<13}{'':>8}  [{time.time()-t:.0f}s]")
        print()

    t = pd.DataFrame(rows)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    print(f"wrote {out}\n")
    piv = t.pivot(index="split", columns="model", values="auprc")
    print("AUPRC by model:")
    print(piv.to_string())


if __name__ == "__main__":
    main()
