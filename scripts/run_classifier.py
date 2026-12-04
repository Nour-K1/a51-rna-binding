"""Does a dedicated binder classifier beat the regressor at the bench question?

The regressor compresses the dynamic range by ~52%: it orders design families
correctly but pulls extremes toward the mean. That is exactly the failure mode
that matters for the only question an experimentalist asks -- will this site
bind. A classifier is never asked to reproduce the magnitude, so compression
cannot cost it the same way.

Reported on AUPRC and precision-at-k, not Pearson: a probability is not an
rscore and correlating the two would be meaningless.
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

from a51_rna_binding.data import load_interactions, load_proteins  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.models import lgbm_fit_predict, lgbm_classifier_fit_predict  # noqa: E402
from a51_rna_binding.evaluate import auprc  # noqa: E402


def precision_at_k(binder: np.ndarray, score: np.ndarray, k: int) -> float:
    k = min(k, len(score))
    top = np.argsort(-score)[:k]
    return float(binder[top].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="L1_structure")
    ap.add_argument("--splits", nargs="*",
                    default=["S1_site", "S2_cluster", "S3_edit_shell", "S4_lopo", "S5_lopo_strict"])
    ap.add_argument("--out", default="results/tables/classifier.csv")
    args = ap.parse_args()

    df = load_interactions()
    extra = {"rbp_table": load_proteins()}
    X, _ = R.build(df, args.rung, extra, protein_mode="columns")
    y = df["y"].to_numpy()
    y_raw = df["y_raw"].to_numpy()
    binder = df["binder"].to_numpy()
    site = df["site"].to_numpy()
    splits = all_splits(df)

    print(f"rung={args.rung}  features={X.shape[1]}  base binder rate={binder.mean():.3f}\n")
    print(f"{'split':<17}{'model':<13}{'AUPRC':>8}{'P@20':>8}{'P@50':>8}{'P@100':>8}{'base':>8}")
    rows = []
    for sname in args.splits:
        split = splits[sname]
        for label, fn in (("regressor", lgbm_fit_predict()),
                          ("classifier", lgbm_classifier_fit_predict())):
            t = time.time()
            oof_p, oof_i = [], []
            for tr, te in split.folds:
                # the classifier thresholds the RAW label, so hand it raw
                target = y_raw if label == "classifier" else y
                # grouped early-stopping slice, like every other fit here
                oof_p.append(fn(X[tr], target[tr], X[te], groups=site[tr]))
                oof_i.append(te)
            idx, pred = np.concatenate(oof_i), np.concatenate(oof_p)
            b = binder[idx]
            rec = {
                "split": sname, "model": label, "rung": args.rung, "n": len(idx),
                "auprc": round(auprc(b, pred), 4),
                "p_at_20": round(precision_at_k(b, pred, 20), 3),
                "p_at_50": round(precision_at_k(b, pred, 50), 3),
                "p_at_100": round(precision_at_k(b, pred, 100), 3),
                "base_rate": round(float(b.mean()), 4),
                "seconds": round(time.time() - t, 1),
            }
            rows.append(rec)
            print(f"{sname:<17}{label:<13}{rec['auprc']:>8.4f}{rec['p_at_20']:>8.2f}"
                  f"{rec['p_at_50']:>8.2f}{rec['p_at_100']:>8.2f}{rec['base_rate']:>8.3f}",
                  flush=True)
        print()

    t = pd.DataFrame(rows)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    print(f"wrote {out}")

    piv = t.pivot(index="split", columns="model", values="auprc")
    piv["gain"] = (piv["classifier"] - piv["regressor"]).round(4)
    print("\nAUPRC, classifier minus regressor:")
    print(piv.to_string())


if __name__ == "__main__":
    main()
