"""Final orthogonal site proposals, with reliability reported but never applied.

Two measurements decide the shape of this script.

Calibration. The binder classifier is well calibrated (Brier 0.098, expected
calibration error 0.010 against a base rate of 0.118), so multiplying predicted
probabilities is a legitimate way to score a conjunction: binds the target AND
not the other two.

Reliability is not a selection criterion. Folding energy per nucleotide is our
strongest predictor of model error, but filtering candidates by it destroys the
result: restricting to the better-folding 70% drops MS2 enrichment from 6.5x to
4.0x and Qbeta from 3.2x to 0.8x, because truly orthogonal sites are
over-represented among the *less* stable ones. That is consistent with the known
binding sites carrying bulges, which destabilise a stem. Stability therefore
predicts where the model is trustworthy, and anti-predicts what is worth
synthesising. Those are different axes and conflating them costs the best
candidates.

So every proposal carries its reliability indicators as an annotation, for the
experimentalist to weigh, and selection is on the orthogonality score alone.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, load_proteins, PROTEINS, BINDER_THRESHOLD  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.design import inverse_fold_candidates, greedy_diverse  # noqa: E402

SEEDS = (0, 1, 2)


def cross(frame):
    out = []
    for p in PROTEINS:
        f = frame.copy()
        f["rbp"] = p
        out.append(f)
    return pd.concat(out, ignore_index=True)


def fit_classifiers(X, y_raw, groups, seeds=SEEDS):
    """One classifier per seed; their spread is the disagreement annotation."""
    import lightgbm as lgb
    from a51_rna_binding.models import _inner_split

    lab = (np.asarray(y_raw) > BINDER_THRESHOLD).astype(int)
    models = []
    for s in seeds:
        val, sub = _inner_split(len(X), groups, s)
        m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                               random_state=s, n_jobs=-1, verbose=-1)
        m.fit(X[sub], lab[sub], eval_set=[(X[val], lab[val])],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
        models.append(m)
    return models


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-protein", type=int, default=5)
    ap.add_argument("--n-candidates", type=int, default=250)
    ap.add_argument("--min-novelty", type=int, default=6)
    ap.add_argument("--min-diversity", type=int, default=8)
    ap.add_argument("--out", default="results/tables/design_final.csv")
    args = ap.parse_args()

    df = load_interactions()
    extra = {"rbp_table": load_proteins()}
    X, _ = R.build(df, "L1_structure", extra, protein_mode="columns")
    models = fit_classifiers(X, df["y_raw"].to_numpy(), df["site"].to_numpy())
    print(f"trained {len(models)} classifiers on all {len(df)} measured pairs")

    # reference distribution of folding energy among MEASURED sites, so the
    # annotation is a percentile the reader can interpret
    measured = df.drop_duplicates("site")
    ref_energy = (measured["mfe"] / measured["site_length"]).to_numpy()

    structs = df.drop_duplicates("structure").nlargest(6, "site_length")["structure"].tolist()
    cands: list[str] = []
    for st in structs:
        cands.extend(inverse_fold_candidates(st, n=args.n_candidates, seed=len(cands)))
    cands = list(dict.fromkeys(cands))

    import RNA
    folded = [RNA.fold(s) for s in cands]
    cd = pd.DataFrame({"aptamer_rna": cands,
                       "structure": [f[0] for f in folded],
                       "mfe": [f[1] for f in folded]})
    cd["site_length"] = cd["aptamer_rna"].str.len()
    cd["site"] = cd["aptamer_rna"]
    print(f"{len(cd)} novel sequences whose MFE fold matches the intended structure")

    cc = cross(cd)
    Xc, _ = R.build(cc, "L1_structure", extra, protein_mode="columns")
    probs = np.stack([m.predict_proba(Xc)[:, 1] for m in models])
    cc["p"] = probs.mean(axis=0)
    cc["p_sd"] = probs.std(axis=0)

    P = cc.pivot_table(index="aptamer_rna", columns="rbp", values="p")
    SD = cc.pivot_table(index="aptamer_rna", columns="rbp", values="p_sd")
    geom = cd.set_index("aptamer_rna")[["mfe", "site_length", "structure"]]
    geom = geom.loc[P.index]

    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein
    novelty = process.cdist(list(P.index), df["site"].drop_duplicates().tolist(),
                            scorer=Levenshtein.distance, workers=-1,
                            dtype=np.uint8).min(axis=1)

    energy = (geom["mfe"] / geom["site_length"]).to_numpy()
    # percentile among measured sites: 0 = most stable, 100 = least stable
    energy_pct = np.searchsorted(np.sort(ref_energy), energy) / len(ref_energy) * 100

    picks = []
    for t in PROTEINS:
        off = [p for p in PROTEINS if p != t]
        score = (P[t] * (1 - P[off[0]]) * (1 - P[off[1]])).to_numpy()
        # The target must be the most likely of the three. Without this the
        # product score can rank a candidate highly whenever the off-targets are
        # moderately low, even when the model actually prefers another protein --
        # four of fifteen proposals failed this before it was imposed.
        is_argmax = (P.values.argmax(axis=1) == list(P.columns).index(t))
        eligible = (novelty >= args.min_novelty) & is_argmax
        sel = pd.DataFrame({
            "sequence": P.index, "score": score, "novelty": novelty,
            "energy_pct": energy_pct,
            "disagreement": SD[t].to_numpy(),
            "structure": geom["structure"].to_numpy(),
        })[eligible].sort_values("score", ascending=False).head(400).reset_index(drop=True)

        if len(sel) == 0:
            print(f"  {t}: no candidate has {t} as its most likely protein", flush=True)
            continue
        print(f"  {t}: {int(eligible.sum())} of {len(P)} candidates have {t} as argmax "
              f"and are novel enough", flush=True)
        keep = greedy_diverse(sel["sequence"].tolist(), sel["score"].to_numpy(),
                              k=args.per_protein, min_dist=args.min_diversity)
        for i in keep:
            r = sel.iloc[i]
            picks.append({
                "target": t,
                "sequence": r["sequence"],
                "structure": r["structure"],
                "P_MS2": round(float(P.loc[r["sequence"], "MS2"]), 3),
                "P_PP7": round(float(P.loc[r["sequence"], "PP7"]), 3),
                "P_Qb": round(float(P.loc[r["sequence"], "Qb"]), 3),
                "orthogonality_score": round(float(r["score"]), 3),
                "min_edit_to_measured": int(r["novelty"]),
                "folding_energy_percentile": round(float(r["energy_pct"]), 1),
                "seed_disagreement": round(float(r["disagreement"]), 4),
            })

    out = pd.DataFrame(picks)
    out.to_csv(ROOT / args.out, index=False)
    cols = ["target", "sequence", "P_MS2", "P_PP7", "P_Qb", "orthogonality_score",
            "min_edit_to_measured", "folding_energy_percentile", "seed_disagreement"]
    print()
    print(out[cols].to_string(index=False))
    print(f"\nwrote {ROOT / args.out}")
    print("\nfolding_energy_percentile: position among measured sites, 0 = most stable.")
    print("It is reported, not filtered on: orthogonal binders are over-represented")
    print("among the less stable sites, so filtering would remove the best candidates.")
    print("Read it as a reliability caveat on the prediction, not as a quality score.")

    chk = out[["P_MS2", "P_PP7", "P_Qb"]].idxmax(axis=1).str.replace("P_", "", regex=False)
    bad = int((chk != out["target"]).sum())
    print(f"\nconsistency check: {bad} proposals whose target is not the most likely "
          f"protein (must be 0)")
    assert bad == 0


if __name__ == "__main__":
    main()
