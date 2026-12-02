"""Orthogonality validation, pooled over all folds, with bootstrap intervals.

The earlier single-fold estimate was underpowered: 237 candidate sites contained
4 truly orthogonal MS2 sites, so one site moved recall@50 by 0.25. Two scorers
that looked separated on one fold reversed on a refit.

This pools every fold of a split, which multiplies the number of positives, and
attaches a bootstrap interval so the width of each claim is visible. Both scorers
are fitted identically, and the random-selection baseline is reported alongside.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import (  # noqa: E402
    load_interactions, load_proteins, PROTEINS, BINDER_THRESHOLD,
)
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.models import lgbm_fit_predict, lgbm_classifier_fit_predict  # noqa: E402

OFF_THR = 1.0


def cross(frame: pd.DataFrame) -> pd.DataFrame:
    out = []
    for p in PROTEINS:
        f = frame.copy()
        f["rbp"] = p
        out.append(f)
    return pd.concat(out, ignore_index=True)


def recall_ci(truly, score, k, n_boot=2000, seed=0):
    """Recall@k with a bootstrap interval over candidate sites."""
    truly = np.asarray(truly, dtype=int)
    score = np.asarray(score, dtype=float)
    n, npos = len(truly), int(truly.sum())
    if npos == 0:
        return float("nan"), float("nan"), float("nan"), 0
    kk = min(k, n)
    point = truly[np.argsort(-score)[:kk]].sum() / npos
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        s = rng.integers(0, n, n)
        tb, sb = truly[s], score[s]
        if tb.sum() == 0:
            continue
        boots.append(tb[np.argsort(-sb)[: min(k, len(sb))]].sum() / tb.sum())
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return float(point), float(lo), float(hi), npos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="S2_cluster")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--out", default="results/tables/orthogonality_pooled.csv")
    args = ap.parse_args()

    df = load_interactions()
    extra = {"rbp_table": load_proteins()}
    X, _ = R.build(df, "L1_structure", extra, protein_mode="columns")
    y, y_raw = df["y"].to_numpy(), df["site"].to_numpy(), 
    y = df["y"].to_numpy()
    y_raw = df["y_raw"].to_numpy()
    site_all = df["site"].to_numpy()
    split = all_splits(df)[args.split]

    frames = []
    for fi, (tr, te) in enumerate(split.folds):
        groups = site_all[tr]
        sites = (df.iloc[te].drop_duplicates("site")
                   [["aptamer_rna", "structure", "mfe", "site"]].reset_index(drop=True))
        if len(sites) < 20:
            continue
        cf = cross(sites)
        Xc, _ = R.build(cf, "L1_structure", extra, protein_mode="columns")
        cf["p"] = lgbm_classifier_fit_predict()(X[tr], y_raw[tr], Xc, groups=groups)
        cf["r"] = lgbm_fit_predict()(X[tr], y[tr], Xc, groups=groups)
        cf["fold"] = fi
        frames.append(cf)
        print(f"  fold {fi}: {len(sites)} held-out sites", flush=True)

    cf = pd.concat(frames, ignore_index=True)
    P = cf.pivot_table(index="site", columns="rbp", values="p")
    Rg = cf.pivot_table(index="site", columns="rbp", values="r")
    truth = df.pivot_table(index="site", columns="rbp", values="y_raw", aggfunc="mean")
    common = P.index.intersection(truth.dropna(subset=list(PROTEINS)).index)
    P, Rg, truth = P.loc[common], Rg.loc[common], truth.loc[common]

    print(f"\nPooled over {len(split.folds)} folds: {len(common)} fully crossed held-out sites")
    print(f"'truly orthogonal' = rscore > {BINDER_THRESHOLD} on target, < {OFF_THR} on both others\n")
    print(f"{'target':<7}{'pos':>5}{'random':>9}{'margin recall':>22}{'product recall':>22}{'lift':>7}")

    rows = []
    for t in PROTEINS:
        off = [p for p in PROTEINS if p != t]
        truly = ((truth[t] > BINDER_THRESHOLD) & (truth[off] < OFF_THR).all(axis=1)).to_numpy()
        margin = (Rg[t] - Rg[off].max(axis=1)).to_numpy()
        product = (P[t] * (1 - P[off[0]]) * (1 - P[off[1]])).to_numpy()
        base = min(args.k, len(truly)) / len(truly)
        rm, rml, rmh, npos = recall_ci(truly, margin, args.k)
        rp, rpl, rph, _ = recall_ci(truly, product, args.k)
        rows.append({
            "target": t, "n_sites": len(common), "n_positive": npos, "k": args.k,
            "random_recall": round(base, 4),
            "recall_margin": round(rm, 4), "margin_lo": round(rml, 4), "margin_hi": round(rmh, 4),
            "recall_product": round(rp, 4), "product_lo": round(rpl, 4), "product_hi": round(rph, 4),
            "lift_product": round(rp / base, 2),
        })
        print(f"{t:<7}{npos:>5}{base:>9.3f}"
              f"{rm:>10.3f} [{rml:.2f},{rmh:.2f}]"
              f"{rp:>10.3f} [{rpl:.2f},{rph:.2f}]"
              f"{rp/base:>7.1f}x")

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / args.out, index=False)
    print(f"\nwrote {ROOT / args.out}")
    print("\nA lift interval spanning 1.0 means the scorer is not distinguishable "
          "from random selection for that protein.")


if __name__ == "__main__":
    main()
