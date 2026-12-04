"""Does dropping the lowest-support feature columns change anything?

results/tables/feature_pruning.csv was quoted in the README and the report but
had no script behind it: it was produced ad hoc and committed, so the claim
could not be regenerated. This reproduces it.

The question is whether the tuned model's heavily restricted feature_fraction
(0.4) means there are too many near-dead columns. A column's *support* here is
the fraction of rows in which it is non-zero; the sparse one-hot and pair-type
columns have very low support by construction. If low-support columns were
noise the model has to work around, removing them should help.

They are not, and it does not. Gradient boosting never splits on a column with
zero gain, so a useless feature costs it nothing: the predictions come back
numerically identical until the threshold starts removing columns that actually
carry signal. feature_fraction works by decorrelating the ensemble, which is a
bagging effect, not by filtering noise.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, load_proteins  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.models import _inner_split  # noqa: E402
from a51_rna_binding.evaluate import pearson  # noqa: E402

TUNED = json.loads((ROOT / "results/tables/gbm_hparams.json").read_text())["best"]


def tuned_fit_predict(seed: int = 0):
    """The tuned booster, with the early-stopping slice grouped by site."""
    import lightgbm as lgb

    def f(Xtr, ytr, Xte, groups=None):
        val, sub = _inner_split(len(Xtr), groups, seed)
        m = lgb.LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1,
                              subsample_freq=1, **TUNED)
        m.fit(Xtr[sub], ytr[sub], eval_set=[(Xtr[val], ytr[val])],
              callbacks=[lgb.early_stopping(80, verbose=False),
                         lgb.log_evaluation(0)])
        return m.predict(Xte)
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*",
                    default=["S1_site", "S2_cluster", "S3_edit_shell"])
    ap.add_argument("--thresholds", nargs="*", type=float,
                    default=[0.0, 0.1, 0.5, 1.0, 2.0, 5.0],
                    help="minimum support, as a percentage of rows")
    ap.add_argument("--out", default="results/tables/feature_pruning.csv")
    args = ap.parse_args()

    df = load_interactions()
    extra = {"rbp_table": load_proteins()}
    X, names = R.build(df, "L1_structure", extra, protein_mode="columns")
    y = df["y"].to_numpy()
    site = df["site"].to_numpy()
    splits = all_splits(df)
    fit = tuned_fit_predict()

    support = (X != 0).mean(axis=0) * 100.0
    print(f"{X.shape[1]} columns; support: min {support.min():.3f}%  "
          f"median {np.median(support):.1f}%\n")

    def score(cols) -> dict:
        out = {}
        for sname in args.splits:
            split = splits[sname]
            preds, idx = [], []
            for tr, te in split.folds:
                preds.append(fit(X[np.ix_(tr, cols)], y[tr],
                                 X[np.ix_(te, cols)], groups=site[tr]))
                idx.append(te)
            i, p = np.concatenate(idx), np.concatenate(preds)
            out[sname] = pearson(y[i], p)
        return out

    rows = []
    for thr in args.thresholds:
        cols = np.nonzero(support > thr)[0] if thr > 0 else np.arange(X.shape[1])
        label = f"aucun ({X.shape[1]})" if thr == 0 else f"> {thr}%"
        s = score(cols)
        # column names kept as committed: seuil, n, S1, S2, S3
        rec = {"seuil": label, "n": int(len(cols)),
               "S1": s.get("S1_site"), "S2": s.get("S2_cluster"),
               "S3": s.get("S3_edit_shell")}
        rows.append(rec)
        print(f"  {label:16s} n={len(cols):>4d}  "
              + "  ".join(f"{k}={v:.4f}" for k, v in s.items()), flush=True)

    out = pd.DataFrame(rows)
    dest = ROOT / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(f"\nwrote {dest}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
