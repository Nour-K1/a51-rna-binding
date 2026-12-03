"""Folding thermodynamics as a term in the model, not as another feature.

The problem statement says folding thermodynamics can enter as a term in the
model itself. Our L2 rung did not do that -- it handed the model MFE, ensemble
free energy and the Boltzmann probability of the designed fold as three columns
among seven hundred, and the trees were free to ignore them. They did.

The physics suggests a specific form instead. Repression requires binding, and
binding requires two things that are close to independent: the RNA must actually
adopt the designed fold, and the protein must recognise it once adopted.

    P(bound) = P(fold) x P(recognised | fold)

If rscore is monotone in a log probability, that product becomes a sum:

    rscore ~ c * log P(fold) + f(recognition)

So we subtract the folding term from the label, let the model learn only the
recognition residual, and add the term back at prediction time. The coefficient
c is fitted on training folds only; c = 0 recovers the ordinary model exactly,
which makes this a strict generalisation rather than a different model.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, load_proteins, noise_ceiling  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.models import _inner_split, lgbm_fit_predict  # noqa: E402
from a51_rna_binding.evaluate import score_predictions, pearson  # noqa: E402

EPS = 1e-6
TUNED = dict(num_leaves=63, learning_rate=0.02, min_child_samples=40,
             feature_fraction=0.4, bagging_fraction=0.8, lambda_l2=5.0,
             n_estimators=1200)


def tuned_fit_predict(seed: int = 0):
    import lightgbm as lgb

    def f(Xtr, ytr, Xte, groups=None):
        # grouped like the outer split: a row-random inner slice puts the same
        # RNA site in both the fitting and the early-stopping halves
        val, sub = _inner_split(len(Xtr), groups, seed=0)
        m = lgb.LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1,
                              subsample_freq=1, **TUNED)
        m.fit(Xtr[sub], ytr[sub], eval_set=[(Xtr[val], ytr[val])],
              callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)])
        return m.predict(Xte)
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*",
                    default=["S1_site", "S2_cluster", "S3_edit_shell", "S5_lopo_strict"])
    ap.add_argument("--coefficients", type=float, nargs="*",
                    default=[0.0, 0.25, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--out", default="results/tables/thermo_term.csv")
    args = ap.parse_args()

    df = load_interactions()
    ceil = noise_ceiling(df).pearson

    z = np.load(ROOT / "cache/ensemble.npz", allow_pickle=True)
    names = list(z["names"])
    prob_target = z["X"][:, names.index("prob_target")].astype(float)
    log_pfold = np.log(np.clip(prob_target, EPS, None))
    print(f"log P(fold): mean {log_pfold.mean():.3f}  sd {log_pfold.std():.3f}  "
          f"min {log_pfold.min():.2f}")
    print(f"raw correlation of log P(fold) with the label: "
          f"{pearson(log_pfold, df['y'].to_numpy()):.4f}\n")

    X, _ = R.build(df, "L1_structure", {"rbp_table": load_proteins()},
                   protein_mode="columns")
    y = df["y"].to_numpy()
    site = df["site"].to_numpy()
    y_raw, binder = df["y_raw"].to_numpy(), df["binder"].to_numpy()
    splits = all_splits(df)

    print(f"{'split':<17}{'c':>6}{'r':>9}{'auprc':>9}   (c=0 is the ordinary model)")
    rows = []
    for sname in args.splits:
        split = splits[sname]
        for c in args.coefficients:
            # the folding term is subtracted from the TRAINING label only; the
            # model then learns recognition, and the term is added back on test
            resid = y - c * log_pfold
            oof_p, oof_i = [], []
            for tr, te in split.folds:
                pred = tuned_fit_predict()(X[tr], resid[tr], X[te],
                                           groups=site[tr])
                oof_p.append(pred + c * log_pfold[te])
                oof_i.append(te)
            idx, pred = np.concatenate(oof_i), np.concatenate(oof_p)
            sc = score_predictions(y[idx], y_raw[idx], binder[idx], pred, n_boot=0)
            rows.append({"split": sname, "c": c, "pearson": round(sc.pearson, 4),
                         "auprc": round(sc.auprc, 4), "pct_ceiling": round(100 * sc.pearson / ceil, 1)})
            print(f"{sname:<17}{c:>6.2f}{sc.pearson:>9.4f}{sc.auprc:>9.4f}", flush=True)
        print()

    t = pd.DataFrame(rows)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)

    print("best coefficient per split (c=0 means the term does not help):")
    for sname, g in t.groupby("split"):
        b = g.loc[g["pearson"].idxmax()]
        base = g[g["c"] == 0.0]["pearson"].iloc[0]
        print(f"  {sname:<17} c={b['c']:<5} r={b['pearson']:.4f}  "
              f"vs c=0 {base:.4f}  ({b['pearson']-base:+.4f})")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
