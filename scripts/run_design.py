"""Propose orthogonal binding sites, and first establish the right to propose them.

Order matters here.  Generating hairpins that a model scores highly is trivial
and proves nothing.  The claim worth making is that the model's *orthogonality
calls* survive contact with sites it has never seen, which is measurable today on
held-out data.  Step 1 measures it; step 2 spends the credit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding.design import (  # noqa: E402
    orthogonality_precision, inverse_fold_candidates, greedy_diverse, PROTEINS,
)
from a51_rna_binding.biophysics import compute_for_sites, FEATURE_NAMES  # noqa: E402

RUNG = "L2_ensemble"


def ensemble_for(frame: pd.DataFrame) -> dict:
    uniq = frame.drop_duplicates("aptamer_rna")[["aptamer_rna", "structure"]]
    M = compute_for_sites(uniq["aptamer_rna"].tolist(), uniq["structure"].tolist(), verbose=False)
    idx = {s: i for i, s in enumerate(uniq["aptamer_rna"].tolist())}
    return {"ensemble": (M[frame["aptamer_rna"].map(idx).to_numpy()], FEATURE_NAMES)}


def fit_model(X, y):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31, random_state=0,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=30,
    ).fit(X, y)


def cross_frame(sites: pd.DataFrame) -> pd.DataFrame:
    """One row per (site, protein) for all three proteins."""
    out = []
    for p in PROTEINS:
        f = sites.copy()
        f["rbp"] = p
        out.append(f)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    df = load_interactions()
    z = np.load(ROOT / "cache/ensemble.npz", allow_pickle=True)
    extra_all = {"ensemble": (z["X"], list(z["names"]))}

    # ---- step 1: can the model call orthogonality on sites it has not seen? ----
    split = all_splits(df)["S2_cluster"]
    train_idx, test_idx = split.folds[0]
    X, _ = R.build(df, RUNG, extra_all, protein_mode="columns")
    model = fit_model(X[train_idx], df["y"].to_numpy()[train_idx])

    test_sites = (df.iloc[test_idx].drop_duplicates("site")
                    [["aptamer_rna", "structure", "mfe", "site"]].reset_index(drop=True))
    cf = cross_frame(test_sites)
    Xc, _ = R.build(cf, RUNG, ensemble_for(cf), protein_mode="columns")
    cf["pred"] = model.predict(Xc)

    pred_wide = cf.pivot_table(index="site", columns="rbp", values="pred")
    true_wide = df.pivot_table(index="site", columns="rbp", values="y_raw", aggfunc="mean")

    print("Held-out orthogonality calls (S2 cluster split, fold 0)")
    print("  'truly orthogonal' = measured rscore > 3.5 on target and < 1.0 on both others\n")
    rows = []
    for target in PROTEINS:
        res = orthogonality_precision(pred_wide, true_wide, target, top_k=50)
        rows.append(res)
        if res["n"]:
            print(f"  {target:4s} n={res['n']:5d}  truly orthogonal {res['n_truly_orthogonal']:4d} "
                  f"({100*res['base_rate']:.1f}% base rate)   "
                  f"precision@{res['top_k']} = {100*res['precision']:.0f}%   "
                  f"enrichment {res['enrichment']:.1f}x")
    pd.DataFrame(rows).to_csv(ROOT / "results/tables/orthogonality_validation.csv", index=False)

    # ---- step 2: propose new sites ----
    print("\nProposing novel orthogonal sites")
    model_all = fit_model(X, df["y"].to_numpy())

    wt_structs = df.drop_duplicates("structure").nlargest(6, "site_length")["structure"].tolist()
    cands = []
    for st in wt_structs:
        cands.extend(inverse_fold_candidates(st, n=150, seed=len(cands)))
    cands = list(dict.fromkeys(cands))
    print(f"  {len(cands)} novel sequences that fold as intended")

    import RNA
    cand_df = pd.DataFrame({"aptamer_rna": cands})
    folds, mfes = zip(*(RNA.fold(s) for s in cands))
    cand_df["structure"] = folds
    cand_df["mfe"] = mfes
    cand_df["site"] = cand_df["aptamer_rna"]

    cc = cross_frame(cand_df)
    Xcc, _ = R.build(cc, RUNG, ensemble_for(cc), protein_mode="columns")
    cc["pred"] = model_all.predict(Xcc)
    wide = cc.pivot_table(index="aptamer_rna", columns="rbp", values="pred")

    # how far is each candidate from anything that was measured?
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein
    measured = df["site"].drop_duplicates().tolist()
    dmat = process.cdist(list(wide.index), measured, scorer=Levenshtein.distance,
                         workers=-1, dtype=np.uint8)
    wide["novelty"] = dmat.min(axis=1)

    picks = []
    for target in PROTEINS:
        others = [p for p in PROTEINS if p != target]
        margin = wide[target] - wide[others].max(axis=1)
        sel = wide[(wide["novelty"] >= 6)].copy()
        sel["margin"] = margin
        sel = sel.sort_values("margin", ascending=False).head(300)
        keep = greedy_diverse(sel.index.tolist(), sel["margin"].to_numpy(), k=5, min_dist=8)
        for i in keep:
            r = sel.iloc[i]
            picks.append({
                "target": target, "sequence": sel.index[i],
                "pred_MS2": round(r["MS2"], 2), "pred_PP7": round(r["PP7"], 2),
                "pred_Qb": round(r["Qb"], 2), "margin": round(r["margin"], 2),
                "min_edit_to_measured": int(r["novelty"]),
            })
    out = pd.DataFrame(picks)
    out.to_csv(ROOT / "results/tables/designed_sites.csv", index=False)
    print(out.to_string(index=False))
    print(f"\nwrote {ROOT}/results/tables/designed_sites.csv")


if __name__ == "__main__":
    main()
