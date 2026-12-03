"""ZHMolGraph-style network-guided prediction, plus an ESM-2 protein side.

Three questions:
  1. Does propagating labels along RNA-RNA similarity help?
  2. Does it collapse on S2, where every test site is guaranteed to have no
     training relative within 3 edits? It must, or the split is not honest.
  3. Does an ESM-2 protein embedding rescue leave-one-protein-out, where the
     amino-acid composition descriptor failed?
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, load_proteins, noise_ceiling  # noqa: E402
from a51_rna_binding.splits import all_splits, site_distance_matrix  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.network_guided import propagation_features  # noqa: E402
from a51_rna_binding.protein_embed import protein_matrix  # noqa: E402
from a51_rna_binding.models import lgbm_fit_predict  # noqa: E402
from a51_rna_binding.evaluate import score_predictions, results_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*",
                    default=["S0_row_random", "S1_site", "S2_cluster"])
    ap.add_argument("--max-folds", type=int, default=3)
    ap.add_argument("--out", default="results/tables/network_guided.csv")
    args = ap.parse_args()

    df = load_interactions()
    ceil = noise_ceiling(df)
    print(f"{ceil}\n")

    sites = df["site"].drop_duplicates().tolist()
    code = {s: i for i, s in enumerate(sites)}
    site_code = df["site"].map(code).to_numpy()
    print("building site distance matrix (cap 5)...", flush=True)
    dist = site_distance_matrix(sites, cap=5)

    z = np.load(ROOT / "cache/ensemble.npz", allow_pickle=True)
    extra = {"ensemble": (z["X"], list(z["names"])), "rbp_table": load_proteins()}
    X_base, _ = R.build(df, "L2b_full", extra, protein_mode="columns")
    print(f"base features: {X_base.shape[1]}")

    rbp = df["rbp"].to_numpy()
    y = df["y"].to_numpy()
    y_raw, binder = df["y_raw"].to_numpy(), df["binder"].to_numpy()

    splits = all_splits(df)
    rows = []
    for sname in args.splits:
        split = splits[sname]
        folds = list(zip(split.fold_names, split.folds))[: args.max_folds]
        print(f"\n=== {sname} ===", flush=True)
        for label in ("base", "base+propagation"):
            oof_p, oof_i = [], []
            for fname, (tr, te) in folds:
                t = time.time()
                if label == "base":
                    X = X_base
                else:
                    prop, _ = propagation_features(site_code, rbp, y, tr, dist)
                    X = np.hstack([X_base, prop])
                pred = lgbm_fit_predict()(X[tr], y[tr], X[te], groups=site_code[tr])
                oof_p.append(pred)
                oof_i.append(te)
            idx, pred = np.concatenate(oof_i), np.concatenate(oof_p)
            sc = score_predictions(y[idx], y_raw[idx], binder[idx], pred, n_boot=300)
            rows.append({"split": sname, "honest": split.honest, "pooled": sc,
                         "per_fold": {}, "rung": label, "model": "lgbm"})
            print(f"  {label:18s} r={sc.pearson:.4f} "
                  f"({100*sc.frac_ceiling(ceil.pearson):.0f}% of ceiling) "
                  f"auprc={sc.auprc:.3f}", flush=True)

    # ---- ESM-2 protein side on leave-one-protein-out ----
    print("\n=== S4_lopo: does an ESM-2 protein embedding transfer? ===", flush=True)
    esm = protein_matrix(df["rbp"].tolist(), load_proteins())
    lopo = splits["S4_lopo"]
    for label, kw in (("esm descriptor", dict(protein_mode="descriptor", protein_block=esm)),
                      ("no protein", dict(protein_mode="none"))):
        X, _ = R.build(df, "L2b_full", extra, **kw)
        for fname, (tr, te) in zip(lopo.fold_names, lopo.folds):
            pred = lgbm_fit_predict()(X[tr], y[tr], X[te], groups=site_code[tr])
            sc = score_predictions(y[te], y_raw[te], binder[te], pred, n_boot=0)
            rows.append({"split": f"S4_lopo {fname}", "honest": True, "pooled": sc,
                         "per_fold": {}, "rung": label, "model": "lgbm"})
            print(f"  {label:15s} {fname:7s} r={sc.pearson:.4f} auprc={sc.auprc:.3f}",
                  flush=True)

    table = results_table(rows, ceil.pearson)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
