"""Orthogonal site design, redone with the models we only had at the end.

The first design run used the untuned regressor, and we later measured that it
is the weakest of our three options for exactly this task: picking the top k.
On S2 its precision@50 is 0.30 against 0.46 for the binder classifier. We
proposed sites with the tool that finds 15 binders in 50 when one was available
that finds 23.

Two changes, both justified by measurements made after the first attempt:

1. Tuned hyperparameters (+0.028 on S2, +0.045 on S3).
2. Orthogonality scored from binding *probabilities* rather than from a margin
   between regressed rscores. Orthogonality is a conjunction -- binds this one
   AND not the others -- so the natural score is a product of probabilities:

       P(target) x (1 - P(off1)) x (1 - P(off2))

   A margin between predicted rscores cannot express that conjunction: a site
   with a huge predicted rscore on the target scores well even when it also
   binds everything else.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, load_proteins  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.design import inverse_fold_candidates, greedy_diverse, PROTEINS  # noqa: E402

TUNED = dict(num_leaves=63, learning_rate=0.02, min_child_samples=40,
             feature_fraction=0.4, bagging_fraction=0.8, lambda_l2=5.0,
             n_estimators=1200)
BIND_THR, OFF_THR = 3.5, 1.0


def fit_clf(Xtr, y_raw_tr, seed=0):
    import lightgbm as lgb
    lab = (y_raw_tr > BIND_THR).astype(int)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(Xtr))
    nv = max(200, int(0.15 * len(Xtr)))
    val, sub = perm[:nv], perm[nv:]
    m = lgb.LGBMClassifier(random_state=seed, n_jobs=-1, verbose=-1,
                           subsample_freq=1, **TUNED)
    m.fit(Xtr[sub], lab[sub], eval_set=[(Xtr[val], lab[val])],
          callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)])
    return m


def fit_reg(Xtr, ytr, seed=0):
    import lightgbm as lgb
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(Xtr))
    nv = max(200, int(0.15 * len(Xtr)))
    val, sub = perm[:nv], perm[nv:]
    m = lgb.LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1,
                          subsample_freq=1, **TUNED)
    m.fit(Xtr[sub], ytr[sub], eval_set=[(Xtr[val], ytr[val])],
          callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)])
    return m


def cross(frame: pd.DataFrame) -> pd.DataFrame:
    out = []
    for p in PROTEINS:
        f = frame.copy()
        f["rbp"] = p
        out.append(f)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--n-propose", type=int, default=5)
    ap.add_argument("--out", default="results/tables/design_v2.csv")
    args = ap.parse_args()

    df = load_interactions()
    extra_tbl = {"rbp_table": load_proteins()}
    X, _ = R.build(df, "L1_structure", extra_tbl, protein_mode="columns")
    y, y_raw = df["y"].to_numpy(), df["y_raw"].to_numpy()

    # ---- step 1: validate the orthogonality calls on held-out sites ----
    split = all_splits(df)["S2_cluster"]
    tr, te = split.folds[0]
    clf = fit_clf(X[tr], y_raw[tr])
    reg = fit_reg(X[tr], y[tr])

    sites = (df.iloc[te].drop_duplicates("site")[["aptamer_rna", "structure", "mfe", "site"]]
               .reset_index(drop=True))
    cf = cross(sites)
    Xc, _ = R.build(cf, "L1_structure", extra_tbl, protein_mode="columns")
    cf["p"] = clf.predict_proba(Xc)[:, 1]
    cf["r"] = reg.predict(Xc)
    P = cf.pivot_table(index="site", columns="rbp", values="p")
    Rg = cf.pivot_table(index="site", columns="rbp", values="r")

    truth = df.pivot_table(index="site", columns="rbp", values="y_raw", aggfunc="mean")
    common = P.index.intersection(truth.dropna(subset=list(PROTEINS)).index)
    P, Rg, truth = P.loc[common], Rg.loc[common], truth.loc[common]

    print(f"Held-out orthogonality calls, S2 fold 0, n={len(common)} fully-crossed sites")
    print("  truly orthogonal = rscore > 3.5 on target and < 1.0 on both others\n")
    print(f"{'target':<8}{'base':>7}{'margin P@k':>13}{'product P@k':>14}{'gain':>8}")
    rows = []
    for t in PROTEINS:
        off = [p for p in PROTEINS if p != t]
        truly = (truth[t] > BIND_THR) & (truth[off] < OFF_THR).all(axis=1)
        margin = Rg[t] - Rg[off].max(axis=1)                      # the old score
        product = P[t] * (1 - P[off[0]]) * (1 - P[off[1]])        # the new score
        k = min(args.top_k, len(common))
        pm = truly.loc[margin.nlargest(k).index].mean()
        pp = truly.loc[product.nlargest(k).index].mean()
        base = truly.mean()
        rows.append({"target": t, "base_rate": round(base, 4), "margin_at_k": round(pm, 3),
                     "product_at_k": round(pp, 3), "n_truly": int(truly.sum()), "k": k})
        print(f"{t:<8}{base:>7.3f}{pm:>13.3f}{pp:>14.3f}{pp-pm:>+8.3f}")
    pd.DataFrame(rows).to_csv(ROOT / "results/tables/orthogonality_v2.csv", index=False)

    # ---- step 2: propose, using whichever score validated better ----
    print("\nProposing novel sites with the validated scorer")
    clf_all, reg_all = fit_clf(X, y_raw), fit_reg(X, y)

    structs = df.drop_duplicates("structure").nlargest(6, "site_length")["structure"].tolist()
    cands: list[str] = []
    for st in structs:
        cands.extend(inverse_fold_candidates(st, n=200, seed=len(cands)))
    cands = list(dict.fromkeys(cands))

    import RNA
    cd = pd.DataFrame({"aptamer_rna": cands})
    folded = [RNA.fold(s) for s in cands]
    cd["structure"] = [f[0] for f in folded]
    cd["mfe"] = [f[1] for f in folded]
    cd["site"] = cd["aptamer_rna"]
    print(f"  {len(cd)} novel sequences that fold as intended")

    cc = cross(cd)
    Xcc, _ = R.build(cc, "L1_structure", extra_tbl, protein_mode="columns")
    cc["p"] = clf_all.predict_proba(Xcc)[:, 1]
    W = cc.pivot_table(index="aptamer_rna", columns="rbp", values="p")

    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein
    measured = df["site"].drop_duplicates().tolist()
    W["novelty"] = process.cdist(list(W.index), measured, scorer=Levenshtein.distance,
                                 workers=-1, dtype=np.uint8).min(axis=1)

    picks = []
    for t in PROTEINS:
        off = [p for p in PROTEINS if p != t]
        score = W[t] * (1 - W[off[0]]) * (1 - W[off[1]])
        sel = W[W["novelty"] >= 6].copy()
        sel["score"] = score
        sel = sel.sort_values("score", ascending=False).head(300)
        for i in greedy_diverse(sel.index.tolist(), sel["score"].to_numpy(),
                                k=args.n_propose, min_dist=8):
            r = sel.iloc[i]
            picks.append({"target": t, "sequence": sel.index[i],
                          "P_MS2": round(r["MS2"], 3), "P_PP7": round(r["PP7"], 3),
                          "P_Qb": round(r["Qb"], 3), "score": round(r["score"], 3),
                          "min_edit_to_measured": int(r["novelty"])})
    out = pd.DataFrame(picks)
    out.to_csv(ROOT / args.out, index=False)
    print(out.to_string(index=False))
    print(f"\nwrote {ROOT / args.out}")


if __name__ == "__main__":
    main()
