"""Does the orthogonality call survive at the distance our candidates actually sit?

Motif-seeded candidates land 6-12 edits from the nearest measured site. Quoting a
pooled orthogonality lift does not establish that the call works *there*: the
pooled figure mixes sites at every distance, and performance usually decays with
novelty.

So the held-out validation is stratified by distance to the nearest training
site. If the lift holds in the 6-12 band, the design claim is supported at the
distance where the proposals live, and the novelty caveat is answered with a
measurement instead of a disclaimer. If it collapses, the proposals need to be
generated closer in -- or the claim dropped.

Two comparability traps, both corrected here.

  Novelty must mean the same thing. A held-out site's distance to its *fold's
  training sites* is not its distance to *all measured sites*: 45% of S2 test
  sites have a closer relative in another test fold, some only 1 edit away. Our
  candidates are scored against every measured site, so the bands are built the
  same way -- distance to all measured sites, excluding the site itself.

  Lift depends on k. A smaller k is more selective and mechanically lifts the
  ratio, so comparing bands at different k is meaningless. k is a fixed fraction
  of each band.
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
from a51_rna_binding.splits import all_splits, site_distance_matrix  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.models import lgbm_classifier_fit_predict  # noqa: E402
from a51_rna_binding.evaluate import recall_at_k  # noqa: E402

OFF_THR = 1.0
BANDS = [(1, 2), (3, 4), (5, 6), (7, 10), (11, 40)]


def cross(frame):
    out = []
    for p in PROTEINS:
        f = frame.copy()
        f["rbp"] = p
        out.append(f)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="S2_cluster")
    ap.add_argument("--k-frac", type=float, default=0.1,
                    help="k as a fraction of the band, so bands stay comparable")
    ap.add_argument("--out", default="results/tables/ortho_by_novelty.csv")
    args = ap.parse_args()

    df = load_interactions()
    extra = {"rbp_table": load_proteins()}
    X, _ = R.build(df, "L1_structure", extra, protein_mode="columns")
    y_raw = df["y_raw"].to_numpy()
    site_all = df["site"].to_numpy()

    sites_u = df["site"].drop_duplicates().tolist()
    code = {s: i for i, s in enumerate(sites_u)}
    site_code = df["site"].map(code).to_numpy()
    print("building site distance matrix (cap 40)...", flush=True)
    dist = site_distance_matrix(sites_u, cap=40)

    split = all_splits(df)[args.split]
    frames = []
    for fi, (tr, te) in enumerate(split.folds):
        sites = (df.iloc[te].drop_duplicates("site")
                   [["aptamer_rna", "structure", "mfe", "site"]].reset_index(drop=True))
        if len(sites) < 20:
            continue
        cf = cross(sites)
        Xc, _ = R.build(cf, "L1_structure", extra, protein_mode="columns")
        cf["p"] = lgbm_classifier_fit_predict()(X[tr], y_raw[tr], Xc, groups=site_all[tr])
        # distance to ALL measured sites excluding the site itself -- the same
        # quantity the candidate novelty filter uses
        te_codes = np.unique(site_code[te])
        block = dist[te_codes].astype(np.int16).copy()
        block[np.arange(len(te_codes)), te_codes] = 999
        nearest = block.min(axis=1)
        dmap = dict(zip([sites_u[c] for c in te_codes], nearest))
        cf["novelty"] = cf["site"].map(dmap)
        frames.append(cf)
        print(f"  fold {fi}: {len(sites)} sites", flush=True)

    cf = pd.concat(frames, ignore_index=True)
    P = cf.pivot_table(index="site", columns="rbp", values="p")
    nov = cf.drop_duplicates("site").set_index("site")["novelty"]
    truth = df.pivot_table(index="site", columns="rbp", values="y_raw", aggfunc="mean")
    common = P.index.intersection(truth.dropna(subset=list(PROTEINS)).index)
    P, truth, nov = P.loc[common], truth.loc[common], nov.loc[common]
    print(f"\n{len(common)} fully crossed held-out sites, "
          f"novelty {int(nov.min())}-{int(nov.max())} edits\n")

    print(f"{'target':<7}{'novelty band':<16}{'sites':>7}{'pos':>5}{'k':>5}"
          f"{'recall':>9}{'random':>9}{'lift':>8}")
    rows = []
    for t in PROTEINS:
        off = [p for p in PROTEINS if p != t]
        truly_all = ((truth[t] > BINDER_THRESHOLD)
                     & (truth[off] < OFF_THR).all(axis=1)).to_numpy()
        score_all = (P[t] * (1 - P[off[0]]) * (1 - P[off[1]])).to_numpy()
        novv = nov.to_numpy()
        for lo, hi in BANDS:
            m = (novv >= lo) & (novv <= hi)
            if m.sum() < 30:
                continue
            k = max(10, int(args.k_frac * m.sum()))
            r, base, npos = recall_at_k(truly_all[m], score_all[m], k)
            if npos == 0:
                continue
            lift = r / base
            rows.append({"target": t, "band": f"{lo}-{hi}", "n_sites": int(m.sum()),
                         "n_positive": npos, "k": k, "recall": round(r, 4),
                         "random_recall": round(base, 4), "lift": round(lift, 2)})
            print(f"{t:<7}{f'{lo}-{hi} edits':<16}{int(m.sum()):>7}{npos:>5}{k:>5}"
                  f"{r:>9.3f}{base:>9.3f}{lift:>8.1f}x")
        print()

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / args.out, index=False)
    print(f"wrote {ROOT / args.out}")
    print("\nThe 6-12 band is where motif-seeded candidates sit. A lift above 1 there "
          "supports the design claim at the distance the proposals occupy.")


if __name__ == "__main__":
    main()
