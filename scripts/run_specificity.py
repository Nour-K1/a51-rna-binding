"""Specificity: does the model distinguish the three proteins, or only rank RNAs?

Overall correlation on this assay is dominated by a shared component -- whether
an RNA is bindable at all. A model predicting an identical value for all three
proteins can therefore score well on Pearson r while carrying no protein-specific
information. Centring each site's measured and predicted values on that site's own
mean removes the shared part and leaves only the contrast between proteins.

Reported alongside overall correlation and binder average precision, because the
three answer different questions and can disagree.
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

from a51_rna_binding.data import load_interactions, load_proteins, PROTEINS  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.models import (  # noqa: E402
    _inner_split, lgbm_fit_predict, lgbm_classifier_fit_predict,
    ridge_cv_fit_predict,
)
from a51_rna_binding.evaluate import specificity, pearson, spearman, auprc  # noqa: E402

TUNED = json.loads((ROOT / "results/tables/gbm_hparams.json").read_text())["best"]


def tuned_predict(seed: int = 0):
    import lightgbm as lgb

    def f(Xtr, ytr, Xte, groups=None):
        # Grouped like the outer split. A row-random inner slice puts the same
        # RNA site in both the fitting and the early-stopping halves, because a
        # site appears with up to three proteins, which overstates inner
        # validation and biases where early stopping fires.
        val, sub = _inner_split(len(Xtr), groups, seed)
        m = lgb.LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1,
                              subsample_freq=1, **TUNED)
        m.fit(Xtr[sub], ytr[sub], eval_set=[(Xtr[val], ytr[val])],
              callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)])
        return m.predict(Xte)
    return f


def per_protein_predict(rbp: np.ndarray, site: np.ndarray | None = None, fit=None):
    fit = fit or tuned_predict()

    def f_factory(tr_idx, te_idx, X, y):
        pred = np.zeros(len(te_idx))
        for p in PROTEINS:
            tr_p = tr_idx[rbp[tr_idx] == p]
            mask = rbp[te_idx] == p
            if mask.sum() == 0:
                continue
            if len(tr_p) < 50:
                pred[mask] = y[tr_idx].mean()
                continue
            # within one protein each site appears once, so the grouping is a
            # no-op here; passed anyway so every call site is consistent
            g = site[tr_p] if site is not None else None
            pred[mask] = fit(X[tr_p], y[tr_p], X[te_idx][mask], groups=g)
        return pred
    return f_factory


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*",
                    default=["S1_site", "S2_cluster", "S3_edit_shell"])
    ap.add_argument("--out", default="results/tables/specificity.csv")
    args = ap.parse_args()

    df = load_interactions()
    extra = {"rbp_table": load_proteins()}
    y, y_raw = df["y"].to_numpy(), df["y_raw"].to_numpy()
    binder = df["binder"].to_numpy()
    site = df["site"].to_numpy()
    rbp = df["rbp"].to_numpy()
    splits = all_splits(df)

    X0, _ = R.build(df, "L0_sequence", extra, protein_mode="columns")
    X1, _ = R.build(df, "L1_structure", extra, protein_mode="columns")
    X1_shared, _ = R.build(df, "L1_structure", extra, protein_mode="none")

    configs = [
        ("ridge pooled (no protein)", X1_shared, "ridge", None),
        ("ridge + protein one-hot", X1, "ridge", None),
        ("LGBM L0 sequence", X0, "lgbm", None),
        ("LGBM L1 structure", X1, "lgbm", None),
        ("LGBM L1 tuned", X1, "tuned", None),
        ("LGBM L1 tuned, per-protein", X1, "per-protein", None),
        ("binder classifier L1", X1, "clf", None),
    ]

    print(f"{'split':<15}{'model':<30}{'overall rho':>12}{'specificity':>13}{'binder AP':>11}")
    rows = []
    for sname in args.splits:
        split = splits[sname]
        for label, X, kind, _ in configs:
            oof_p, oof_i = [], []
            for tr, te in split.folds:
                if kind == "ridge":
                    p = ridge_cv_fit_predict()(X[tr], y[tr], X[te])
                elif kind == "lgbm":
                    p = lgbm_fit_predict()(X[tr], y[tr], X[te], groups=site[tr])
                elif kind == "tuned":
                    p = tuned_predict()(X[tr], y[tr], X[te], groups=site[tr])
                elif kind == "per-protein":
                    p = per_protein_predict(rbp, site)(tr, te, X, y)
                else:
                    p = lgbm_classifier_fit_predict()(X[tr], y_raw[tr], X[te],
                                                      groups=site[tr])
                oof_p.append(p)
                oof_i.append(te)
            idx, pred = np.concatenate(oof_i), np.concatenate(oof_p)
            rec = {
                "split": sname, "model": label,
                "overall_rho": round(spearman(y_raw[idx], pred), 4),
                "overall_r": round(pearson(y[idx], pred), 4),
                "specificity": round(specificity(site[idx], y[idx], pred), 4),
                "binder_ap": round(auprc(binder[idx], pred), 4),
                "n": len(idx),
            }
            rows.append(rec)
            print(f"{sname:<15}{label:<30}{rec['overall_rho']:>12.4f}"
                  f"{rec['specificity']:>13.4f}{rec['binder_ap']:>11.4f}", flush=True)
        print()

    t = pd.DataFrame(rows)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
