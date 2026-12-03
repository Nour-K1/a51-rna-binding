"""One model per coat protein, versus one shared model.

Katz et al.'s own conclusion is that each coat protein's binding depends on its
own set of sequence and structural features. Our models so far are shared, with
the protein appended as three one-hot columns, which lets the trees build
protein-specific splits but forces them to spend capacity discovering a division
the biology hands us for free. Our own attribution agrees: Qbeta peaks at offset
-8 while MS2 and PP7 peak on the loop.

The trade is capacity against data. Each per-protein model sees roughly a third
of the rows, so if the proteins share more than they differ, splitting will hurt.
That is the question.

A per-protein model cannot do leave-one-protein-out at all -- there is no model
for a protein never seen -- so those splits are excluded rather than faked.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, load_proteins, noise_ceiling, PROTEINS  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.models import lgbm_fit_predict  # noqa: E402
from a51_rna_binding.evaluate import score_predictions, results_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="L1_structure")
    ap.add_argument("--splits", nargs="*", default=["S1_site", "S2_cluster", "S3_edit_shell"])
    ap.add_argument("--out", default="results/tables/per_protein.csv")
    args = ap.parse_args()

    df = load_interactions()
    ceil = noise_ceiling(df).pearson
    extra = {"rbp_table": load_proteins()}
    X, _ = R.build(df, args.rung, extra, protein_mode="columns")
    y = df["y"].to_numpy()
    y_raw, binder = df["y_raw"].to_numpy(), df["binder"].to_numpy()
    rbp = df["rbp"].to_numpy()
    site = df["site"].to_numpy()
    splits = all_splits(df)

    print(f"rung={args.rung}  features={X.shape[1]}  ceiling={ceil:.3f}\n")
    rows = []
    for sname in args.splits:
        split = splits[sname]
        print(f"=== {sname} ===", flush=True)
        for label in ("shared", "per-protein"):
            t = time.time()
            oof_p, oof_i = [], []
            for tr, te in split.folds:
                if label == "shared":
                    # grouped early-stopping slice: a row-random one leaks sites
                    # between the fitting and validation halves
                    oof_p.append(lgbm_fit_predict()(X[tr], y[tr], X[te],
                                                    groups=site[tr]))
                    oof_i.append(te)
                else:
                    pred = np.zeros(len(te))
                    for p in PROTEINS:
                        tr_p = tr[rbp[tr] == p]
                        te_mask = rbp[te] == p
                        if te_mask.sum() == 0:
                            continue
                        if len(tr_p) < 50:
                            pred[te_mask] = y[tr].mean()
                            continue
                        # a no-op within one protein, where each site appears
                        # once, but passed so every call site is consistent
                        pred[te_mask] = lgbm_fit_predict()(X[tr_p], y[tr_p],
                                                           X[te][te_mask],
                                                           groups=site[tr_p])
                    oof_p.append(pred)
                    oof_i.append(te)
            idx, pred = np.concatenate(oof_i), np.concatenate(oof_p)
            sc = score_predictions(y[idx], y_raw[idx], binder[idx], pred, n_boot=200)
            rows.append({"split": sname, "honest": split.honest, "pooled": sc,
                         "per_fold": {}, "rung": args.rung, "model": label})
            print(f"  {label:12s} r={sc.pearson:.4f} ({100*sc.pearson/ceil:.0f}% of ceiling) "
                  f"auprc={sc.auprc:.3f}  [{time.time()-t:.0f}s]", flush=True)

            # per-protein breakdown of the same predictions
            for p in PROTEINS:
                m = rbp[idx] == p
                if m.sum() > 50:
                    s2 = score_predictions(y[idx][m], y_raw[idx][m], binder[idx][m],
                                           pred[m], n_boot=0)
                    print(f"      {p:4s} r={s2.pearson:.4f} auprc={s2.auprc:.3f}", flush=True)
        print()

    table = results_table(rows, ceil)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
