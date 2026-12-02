"""MLP versus boosted trees, on overall correlation, specificity and binder ranking."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, load_proteins, PROTEINS  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.mlp import MlpConfig, fit_predict_fold  # noqa: E402
from a51_rna_binding.evaluate import specificity, pearson, spearman, auprc  # noqa: E402

TUNED = json.loads((ROOT / "results/tables/gbm_hparams.json").read_text())["best"]


def tuned_tree(seed=0):
    import lightgbm as lgb
    from a51_rna_binding.models import _inner_split

    def f(Xtr, ytr, Xte, groups=None):
        val, sub = _inner_split(len(Xtr), groups, seed)
        m = lgb.LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1,
                              subsample_freq=1, **TUNED)
        m.fit(Xtr[sub], ytr[sub], eval_set=[(Xtr[val], ytr[val])],
              callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)])
        return m.predict(Xte)
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["S1_site", "S2_cluster", "S3_edit_shell"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--out", default="results/tables/mlp.csv")
    args = ap.parse_args()

    df = load_interactions()
    X, _ = R.build(df, "L1_structure", {"rbp_table": load_proteins()}, protein_mode="columns")
    X = np.asarray(X, dtype=np.float32)
    X_rna, _ = R.build(df, "L1_structure", {"rbp_table": load_proteins()}, protein_mode="none")
    X_rna = np.asarray(X_rna, dtype=np.float32)

    y, y_raw = df["y"].to_numpy(), df["y_raw"].to_numpy()
    binder, site = df["binder"].to_numpy(), df["site"].to_numpy()
    pidx = df["rbp"].map({p: i for i, p in enumerate(PROTEINS)}).to_numpy()
    splits = all_splits(df)

    print(f"features: flat {X.shape[1]}, RNA-only {X_rna.shape[1]}\n")
    print(f"{'split':<15}{'model':<28}{'overall r':>11}{'specificity':>13}{'binder AP':>11}")
    rows = []
    for sname in args.splits:
        split = splits[sname]
        configs = [
            ("boosted trees (tuned)", "tree", X),
            ("MLP 1024-512 flat", "flat", X),
            ("MLP 1024-512 multi-head", "multi-head", X_rna),
            ("MLP 2048-1024 flat", "flat-big", X),
        ]
        for label, kind, Xuse in configs:
            t0 = time.time()
            acc = []
            for seed in range(args.seeds if kind != "tree" else 1):
                oof_p, oof_i = [], []
                for tr, te in split.folds:
                    groups = site[tr]
                    if kind == "tree":
                        p = tuned_tree()(Xuse[tr], y[tr], Xuse[te], groups=groups)
                    else:
                        cfg = MlpConfig(
                            hidden=(2048, 1024) if kind == "flat-big" else (1024, 512),
                            epochs=args.epochs, seed=seed)
                        variant = "multi-head" if kind == "multi-head" else "flat"
                        p = fit_predict_fold(tr, te, Xuse, y, pidx, cfg,
                                             variant=variant, groups=groups)
                    oof_p.append(p)
                    oof_i.append(te)
                idx, pred = np.concatenate(oof_i), np.concatenate(oof_p)
                acc.append((pearson(y[idx], pred),
                            specificity(site[idx], y[idx], pred),
                            auprc(binder[idx], pred)))
            a = np.array(acc)
            m, sd = a.mean(axis=0), a.std(axis=0)
            rows.append({"split": sname, "model": label, "seeds": len(acc),
                         "pearson": round(m[0], 4), "pearson_sd": round(sd[0], 4),
                         "specificity": round(m[1], 4), "specificity_sd": round(sd[1], 4),
                         "binder_ap": round(m[2], 4), "binder_ap_sd": round(sd[2], 4),
                         "seconds": round(time.time() - t0, 1)})
            print(f"{sname:<15}{label:<28}{m[0]:>11.4f}{m[1]:>13.4f}{m[2]:>11.4f}", flush=True)
        print(flush=True)

    t = pd.DataFrame(rows)
    t.to_csv(ROOT / args.out, index=False)
    print(f"wrote {ROOT / args.out}\n")
    for metric in ("pearson", "specificity", "binder_ap"):
        p = t.pivot(index="split", columns="model", values=metric)
        print(f"{metric}:")
        print(p.round(4).to_string())
        print()


if __name__ == "__main__":
    main()
