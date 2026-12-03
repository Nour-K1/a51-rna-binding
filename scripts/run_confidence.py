"""Can we predict which predictions are reliable?

A predictor is more useful when it says where it should not be trusted. Four
candidate indicators are available without training anything new:

  folding stability     free energy per nucleotide of the designed site
  folding certainty     Boltzmann probability of the designed fold; ensemble diversity
  model disagreement    spread across independently seeded models on the same fold
  sequence novelty      edit distance to the nearest training site, computed per fold

Each is scored two ways. First, rank correlation with absolute error -- does the
indicator track where the model is wrong. Second, a coverage curve: sort by the
indicator, retain the most confident fraction, and measure error and correlation
among those retained. Random selection is the reference, since any subset of a
fixed size has the full-set error in expectation.

Important distinction, kept throughout: filtering to a favourable subset is not
the same as predicting reliability. The coverage curve shows what filtering buys;
it does not deliver a calibrated interval.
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
from a51_rna_binding.splits import all_splits, site_distance_matrix  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.evaluate import spearman, pearson, specificity  # noqa: E402
from a51_rna_binding.models import _inner_split  # noqa: E402

TUNED = json.loads((ROOT / "results/tables/gbm_hparams.json").read_text())["best"]
SEEDS = (0, 1, 2, 3, 4)


def fit_seeds(Xtr, ytr, Xte, groups=None):
    """Predictions from several seeds; their spread is the disagreement signal.

    The early-stopping slice is grouped like the outer split. A row-random one
    puts the same RNA site in both halves, because a site appears with up to
    three proteins.
    """
    import lightgbm as lgb
    val, sub = _inner_split(len(Xtr), groups, seed=0)
    out = []
    for s in SEEDS:
        m = lgb.LGBMRegressor(random_state=s, n_jobs=-1, verbose=-1,
                              subsample_freq=1, **TUNED)
        m.fit(Xtr[sub], ytr[sub], eval_set=[(Xtr[val], ytr[val])],
              callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)])
        out.append(m.predict(Xte))
    return np.vstack(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["S1_site", "S2_cluster", "S3_edit_shell"])
    ap.add_argument("--out", default="results/tables/confidence.csv")
    ap.add_argument("--curve-out", default="results/tables/confidence_coverage.csv")
    args = ap.parse_args()

    df = load_interactions()
    y, site = df["y"].to_numpy(), df["site"].to_numpy()
    X, _ = R.build(df, "L1_structure", {"rbp_table": load_proteins()}, protein_mode="columns")

    # folding descriptors, joined by site
    z = np.load(ROOT / "cache/ensemble.npz", allow_pickle=True)
    enames = list(z["names"])
    ens = z["X"]
    mfe_per_nt = df["mfe"].to_numpy() / df["site_length"].to_numpy()
    prob_target = ens[:, enames.index("prob_target")]
    ens_div = ens[:, enames.index("ens_diversity")]

    sites = df["site"].drop_duplicates().tolist()
    code = {s: i for i, s in enumerate(sites)}
    site_code = df["site"].map(code).to_numpy()
    dist = site_distance_matrix(sites, cap=8)

    splits = all_splits(df)
    rows, curves = [], []

    for sname in args.splits:
        split = splits[sname]
        preds, idxs, novelty = [], [], []
        for tr, te in split.folds:
            P = fit_seeds(X[tr], y[tr], X[te], groups=site[tr])
            preds.append(P)
            idxs.append(te)
            tr_sites = np.unique(site_code[tr])
            block = dist[np.ix_(np.unique(site_code[te]), tr_sites)]
            nearest = dict(zip(np.unique(site_code[te]), block.min(axis=1)))
            novelty.append(np.array([nearest[c] for c in site_code[te]], dtype=float))

        idx = np.concatenate(idxs)
        P = np.hstack(preds)
        pred = P.mean(axis=0)
        disagree = P.std(axis=0)
        nov = np.concatenate(novelty)
        err = np.abs(pred - y[idx])

        indicators = {
            "folding energy per nt": mfe_per_nt[idx],       # less negative = less stable
            "model disagreement": disagree,
            "ensemble diversity": ens_div[idx],
            "probability of designed fold": -prob_target[idx],
            "sequence novelty": nov,
        }
        print(f"=== {sname} ===  n={len(idx)}  mean |error| = {err.mean():.3f}", flush=True)
        for name, v in indicators.items():
            rho = spearman(v, err)
            rows.append({"split": sname, "indicator": name,
                         "rho_with_abs_error": round(rho, 4), "n": len(idx)})
            print(f"   {name:<30} rho with |error| = {rho:+.4f}", flush=True)

        # coverage curves: retain the most confident fraction, by each indicator
        for name, v in list(indicators.items()) + [("random", None)]:
            for frac in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0):
                k = max(20, int(frac * len(idx)))
                if v is None:
                    rng = np.random.default_rng(0)
                    keep = rng.permutation(len(idx))[:k]
                else:
                    keep = np.argsort(v)[:k]      # low indicator = more confident
                curves.append({
                    "split": sname, "indicator": name, "coverage": frac,
                    "mean_abs_error": round(float(err[keep].mean()), 4),
                    "pearson": round(pearson(y[idx][keep], pred[keep]), 4),
                    "specificity": round(specificity(site[idx][keep], y[idx][keep], pred[keep]), 4),
                    "n_kept": k,
                })
        print(flush=True)

    pd.DataFrame(rows).to_csv(ROOT / args.out, index=False)
    pd.DataFrame(curves).to_csv(ROOT / args.curve_out, index=False)
    print(f"wrote {ROOT / args.out}")
    print(f"wrote {ROOT / args.curve_out}")

    c = pd.DataFrame(curves)
    for sname in args.splits:
        sub = c[(c.split == sname) & (c.coverage.isin([0.3, 0.7, 1.0]))]
        print(f"\n{sname}: mean |error| by retained fraction")
        print(sub.pivot_table(index="indicator", columns="coverage",
                              values="mean_abs_error").round(3).to_string())


if __name__ == "__main__":
    main()
