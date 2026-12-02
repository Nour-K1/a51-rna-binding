"""Specificity of the deep-net baseline, which the first specificity run never scored.

results/tables/specificity.csv contains only the models run_specificity.py fits:
ridge, the tree variants and the binder classifier. The convolutional net was
scored for overall correlation but never for specificity, because run_cnn.py
writes scores and discards its out-of-fold predictions. That left the specificity
figure comparing our model against ridge, which is the weakest thing we trained
rather than the baseline the challenge is defined against.

This script keeps the predictions. It scores, on exactly the same rows:

  * the 1-D convolutional net on sequence alone -- the published architecture;
  * the same net with the predicted structure as extra input channels;
  * gradient-boosted trees on k-mers alone;
  * gradient-boosted trees on k-mers plus the hairpin structure features.

Every model is pooled over the first three site-grouped folds, which is what
run_cnn.py's --max-folds default gives the nets, so the four rows are a
like-for-like comparison and not a comparison across row sets.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, load_proteins, noise_ceiling  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.features import protein_onehot  # noqa: E402
from a51_rna_binding.cnn import CnnConfig, encode, fit_predict_fold  # noqa: E402
from a51_rna_binding.models import lgbm_fit_predict  # noqa: E402
from a51_rna_binding.evaluate import specificity, pearson, spearman, auprc  # noqa: E402


def cnn_oof(df, split, folds, use_structure: bool, epochs: int):
    """Out-of-fold predictions from the 1-D CNN over the given folds."""
    uniq = df.drop_duplicates("aptamer_rna")
    seqs = uniq["aptamer_rna"].tolist()
    code = {s: i for i, s in enumerate(seqs)}
    graphs = encode(seqs, uniq["structure"].tolist(), use_structure=use_structure)
    seq_code = df["aptamer_rna"].map(code).to_numpy()
    P, _ = protein_onehot(df["rbp"].tolist())
    y = df["y"].to_numpy().astype(np.float32)
    cfg = CnnConfig(epochs=epochs, use_structure=use_structure)

    preds, idxs = [], []
    for fname, (tr, te) in folds:
        t = time.time()
        preds.append(fit_predict_fold(tr, te, seq_code, graphs, P, y, cfg))
        idxs.append(te)
        print(f"    {fname}: {len(te)} rows [{time.time() - t:.0f}s]", flush=True)
    return np.concatenate(idxs), np.concatenate(preds)


def tree_oof(df, X, folds):
    """Out-of-fold predictions from the boosted trees over the given folds.

    Uses models.lgbm_fit_predict, whose inner early-stopping slice is grouped by
    site. run_specificity.py defines its own tuned_predict with a row-random
    inner slice, which leaks sites between the fitting and validation halves.
    """
    fit = lgbm_fit_predict()
    site = df["site"].to_numpy() if "site" in df.columns else None
    y = df["y"].to_numpy()
    preds, idxs = [], []
    for fname, (tr, te) in folds:
        t = time.time()
        groups = site[tr] if site is not None else None
        preds.append(np.asarray(fit(X[tr], y[tr], X[te], groups), dtype=float))
        idxs.append(te)
        print(f"    {fname}: {len(te)} rows [{time.time() - t:.0f}s]", flush=True)
    return np.concatenate(idxs), np.concatenate(preds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="S1_site")
    ap.add_argument("--max-folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--out", default="results/tables/specificity_baseline.csv")
    args = ap.parse_args()

    df = load_interactions()
    ceil = noise_ceiling(df)
    print(f"{ceil}\n")

    split = all_splits(df)[args.split]
    folds = list(zip(split.fold_names, split.folds))[: args.max_folds]
    print(f"{args.split}: {len(folds)} of {len(split)} folds\n")

    site = df["site"].to_numpy()
    y = df["y"].to_numpy()
    y_raw = df["y_raw"].to_numpy()
    binder = df["binder"].to_numpy()

    rows = []

    def record(name, idx, pred):
        rows.append({
            "split": args.split,
            "model": name,
            "folds_used": len(folds),
            "folds_total": len(split),
            "n": len(idx),
            "overall_r": round(pearson(y[idx], pred), 4),
            "overall_rho": round(spearman(y_raw[idx], pred), 4),
            "specificity": round(specificity(site[idx], y[idx], pred), 4),
            "binder_ap": round(auprc(binder[idx], pred), 4),
        })
        r = rows[-1]
        print(f"  -> {name}: r={r['overall_r']} specificity={r['specificity']} "
              f"AP={r['binder_ap']} (n={r['n']})\n", flush=True)

    print("1-D convolutional net, sequence only", flush=True)
    idx, pred = cnn_oof(df, split, folds, use_structure=False, epochs=args.epochs)
    record("CNN sequence only", idx, pred)

    print("1-D convolutional net + predicted structure", flush=True)
    idx, pred = cnn_oof(df, split, folds, use_structure=True, epochs=args.epochs)
    record("CNN + predicted structure", idx, pred)

    extra = {"rbp_table": load_proteins()}
    for rung, label in (("L0_sequence", "boosted trees, k-mers only"),
                        ("L1_structure", "boosted trees + hairpin structure")):
        X, _ = R.build(df, rung, extra, protein_mode="columns")
        print(f"{label} ({X.shape[1]} features)", flush=True)
        idx, pred = tree_oof(df, X, folds)
        record(label, idx, pred)

    out = pd.DataFrame(rows)
    dest = ROOT / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(out.to_string(index=False))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
