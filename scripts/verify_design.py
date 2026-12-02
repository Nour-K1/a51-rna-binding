"""Verification pass over the design and classifier pipeline.

Checks the specific ways these two could be silently wrong, then re-reports the
orthogonality result with recall@k rather than precision@k.

Why recall. With 4 truly orthogonal MS2 sites among 237 candidates, precision@50
cannot exceed 4/50 = 0.08 however good the ranking is. Quoting 0.080 therefore
looks like a weak result when it is in fact a perfect one. Recall@k has no
ceiling, and recall divided by k/n is exactly the enrichment over random
selection, which is the quantity the design claim rests on.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, load_proteins, PROTEINS, BINDER_THRESHOLD  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.models import lgbm_fit_predict, lgbm_classifier_fit_predict  # noqa: E402
from a51_rna_binding.evaluate import recall_at_k  # noqa: E402

OFF_THR = 1.0


def cross(frame: pd.DataFrame) -> pd.DataFrame:
    out = []
    for p in PROTEINS:
        f = frame.copy()
        f["rbp"] = p
        out.append(f)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    df = load_interactions()
    extra = {"rbp_table": load_proteins()}
    y, y_raw = df["y"].to_numpy(), df["y_raw"].to_numpy()

    print("=" * 72)
    print("CHECK 1  feature construction is identical across frames")
    print("=" * 72)
    _, n_main = R.build(df.head(50), "L1_structure", extra, protein_mode="columns")
    sub = df.head(50).drop_duplicates("site")[["aptamer_rna", "structure", "mfe", "site"]]
    _, n_cross = R.build(cross(sub), "L1_structure", extra, protein_mode="columns")
    same = n_main == n_cross
    print(f"  column names identical: {same}  ({len(n_main)} vs {len(n_cross)})")
    assert same, "candidate frames would get a different feature layout"

    print("\n" + "=" * 72)
    print("CHECK 2  classifier label matches the stated threshold")
    print("=" * 72)
    lab_from_raw = (y_raw > BINDER_THRESHOLD).sum()
    lab_from_clipped = (y > BINDER_THRESHOLD).sum()
    print(f"  positives from raw rscore     : {lab_from_raw}")
    print(f"  positives from clipped label  : {lab_from_clipped}")
    print(f"  dataset 'binder' column        : {int(df['binder'].sum())}")
    assert lab_from_raw == lab_from_clipped == int(df["binder"].sum()), "threshold mismatch"
    print("  identical, so passing either label to the classifier is equivalent")

    print("\n" + "=" * 72)
    print("CHECK 3  orthogonality truth uses held-out sites only")
    print("=" * 72)
    split = all_splits(df)["S2_cluster"]
    tr, te = split.folds[0]
    train_sites = set(df["site"].to_numpy()[tr])
    test_sites = set(df["site"].to_numpy()[te])
    print(f"  train sites {len(train_sites)}, test sites {len(test_sites)}, "
          f"overlap {len(train_sites & test_sites)}")
    assert not (train_sites & test_sites)

    print("\n" + "=" * 72)
    print("CHECK 4  orthogonality, reported with recall@k")
    print("=" * 72)
    X, _ = R.build(df, "L1_structure", extra, protein_mode="columns")
    groups = df["site"].to_numpy()[tr]
    clf = lgbm_classifier_fit_predict()
    reg = lgbm_fit_predict()

    sites = (df.iloc[te].drop_duplicates("site")[["aptamer_rna", "structure", "mfe", "site"]]
               .reset_index(drop=True))
    cf = cross(sites)
    Xc, _ = R.build(cf, "L1_structure", extra, protein_mode="columns")

    # one fit per scorer, applied to every candidate-protein pair
    import lightgbm as lgb
    from a51_rna_binding.models import _inner_split
    val, sub_i = _inner_split(len(tr), groups, 0)
    lab = (y_raw[tr] > BINDER_THRESHOLD).astype(int)
    mc = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                            random_state=0, n_jobs=-1, verbose=-1)
    mc.fit(X[tr][sub_i], lab[sub_i], eval_set=[(X[tr][val], lab[val])],
           callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
    mr = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=31,
                           random_state=0, n_jobs=-1, verbose=-1)
    mr.fit(X[tr][sub_i], y[tr][sub_i], eval_set=[(X[tr][val], y[tr][val])],
           callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])

    cf["p"] = mc.predict_proba(Xc)[:, 1]
    cf["r"] = mr.predict(Xc)
    P = cf.pivot_table(index="site", columns="rbp", values="p")
    Rg = cf.pivot_table(index="site", columns="rbp", values="r")
    truth = df.pivot_table(index="site", columns="rbp", values="y_raw", aggfunc="mean")
    common = P.index.intersection(truth.dropna(subset=list(PROTEINS)).index)
    P, Rg, truth = P.loc[common], Rg.loc[common], truth.loc[common]
    print(f"  fully crossed held-out sites: {len(common)}\n")

    rows = []
    print(f"{'target':<7}{'pos':>5}{'k':>5}{'rand recall':>13}"
          f"{'recall margin':>15}{'recall product':>16}{'lift':>7}")
    for t in PROTEINS:
        off = [p for p in PROTEINS if p != t]
        truly = ((truth[t] > BINDER_THRESHOLD) & (truth[off] < OFF_THR).all(axis=1)).to_numpy()
        margin = (Rg[t] - Rg[off].max(axis=1)).to_numpy()
        product = (P[t] * (1 - P[off[0]]) * (1 - P[off[1]])).to_numpy()
        k = 50
        rm, base, npos = recall_at_k(truly, margin, k)
        rp, _, _ = recall_at_k(truly, product, k)
        rows.append({"target": t, "n_sites": len(common), "n_positive": npos, "k": k,
                     "random_recall": round(base, 4),
                     "recall_margin": round(rm, 4), "recall_product": round(rp, 4),
                     "lift_product": round(rp / base, 2),
                     "precision_at_k_ceiling": round(min(npos, k) / k, 4)})
        print(f"{t:<7}{npos:>5}{k:>5}{base:>13.3f}{rm:>15.3f}{rp:>16.3f}{rp/base:>7.1f}x")

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/tables/orthogonality_v3.csv", index=False)
    print(f"\nwrote {ROOT}/results/tables/orthogonality_v3.csv")
    print("\nprecision@50 ceilings (why precision was the wrong headline):")
    for r in rows:
        print(f"  {r['target']:<5} {r['n_positive']:>3} positives -> "
              f"precision@50 can never exceed {r['precision_at_k_ceiling']:.3f}")


if __name__ == "__main__":
    main()
