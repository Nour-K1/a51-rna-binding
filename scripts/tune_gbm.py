"""Hyperparameter search for the gradient booster -- never touching a test set.

Every ablation so far compared feature sets using hyperparameters I picked once
by hand and never revisited. That is a real gap: the comparisons are fair to each
other, but the absolute numbers are whatever untuned defaults happen to give.

Honesty constraint. Tuning against the splits we report would be optimistic bias
dressed up as an improvement. So the search uses ONLY training rows from S1
fold 0, carving an inner validation slice grouped by site, exactly as the outer
split is. The chosen configuration is then frozen and evaluated everywhere, with
no re-tuning once test numbers are visible.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, load_proteins  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.evaluate import pearson  # noqa: E402

GRID = {
    "num_leaves": [15, 31, 63, 127, 255],
    "learning_rate": [0.02, 0.03, 0.05, 0.08],
    "min_child_samples": [5, 10, 20, 40, 80],
    "feature_fraction": [0.4, 0.6, 0.8, 1.0],
    "bagging_fraction": [0.6, 0.8, 1.0],
    "lambda_l2": [0.0, 1.0, 5.0, 20.0],
    "n_estimators": [600, 1200, 2000],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="L1_structure")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/tables/gbm_hparams.json")
    args = ap.parse_args()

    import lightgbm as lgb

    df = load_interactions()
    X, _ = R.build(df, args.rung, {"rbp_table": load_proteins()}, protein_mode="columns")
    y = df["y"].to_numpy()
    sites = df["site"].to_numpy()

    # ONLY the training rows of S1 fold 0 are visible here
    train_idx, _held_out = all_splits(df)["S1_site"].folds[0]
    rng = np.random.default_rng(args.seed)

    tr_sites = np.unique(sites[train_idx])
    val_sites = set(rng.permutation(tr_sites)[: int(len(tr_sites) * 0.2)].tolist())
    is_val = np.array([s in val_sites for s in sites[train_idx]])
    fit_idx, val_idx = train_idx[~is_val], train_idx[is_val]
    print(f"tuning on {len(fit_idx)} rows, inner validation {len(val_idx)} rows "
          f"(site-grouped, test never seen)\n")

    baseline = dict(num_leaves=31, learning_rate=0.05, min_child_samples=20,
                    feature_fraction=1.0, bagging_fraction=1.0, lambda_l2=0.0,
                    n_estimators=600)

    def evaluate(params: dict) -> float:
        m = lgb.LGBMRegressor(
            random_state=args.seed, n_jobs=-1, verbose=-1,
            subsample_freq=1 if params["bagging_fraction"] < 1.0 else 0,
            **{k: v for k, v in params.items()},
        )
        m.fit(X[fit_idx], y[fit_idx], eval_set=[(X[val_idx], y[val_idx])],
              callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)])
        return pearson(m.predict(X[val_idx]), y[val_idx])

    t0 = time.time()
    base_r = evaluate(baseline)
    print(f"baseline (hand-picked defaults): inner val r = {base_r:.4f}  "
          f"[{time.time()-t0:.0f}s]\n")

    best, best_r = baseline, base_r
    for i in range(args.trials):
        cand = {k: v[rng.integers(len(v))] for k, v in GRID.items()}
        cand = {k: (float(v) if isinstance(v, (np.floating,)) else
                    int(v) if isinstance(v, (np.integer,)) else v)
                for k, v in cand.items()}
        r = evaluate(cand)
        flag = ""
        if r > best_r:
            best, best_r, flag = cand, r, "  <- best"
        print(f"  trial {i+1:>2}/{args.trials}  r={r:.4f}{flag}", flush=True)

    gain = best_r - base_r
    print(f"\nbest inner-val r = {best_r:.4f} (baseline {base_r:.4f}, gain {gain:+.4f})")
    print(json.dumps(best, indent=2))
    if gain <= 0.002:
        print("\nNOTE: the gain is within noise. The hand-picked defaults were "
              "already near-optimal and we should say so rather than claim a win.")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"best": best, "best_inner_val_r": best_r, "baseline": baseline,
         "baseline_inner_val_r": base_r, "gain": gain, "trials": args.trials,
         "tuned_on": "S1_site fold0 training rows, inner site-grouped validation"},
        indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
