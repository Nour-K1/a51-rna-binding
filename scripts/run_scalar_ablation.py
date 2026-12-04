"""Leave-one-out over the twelve hairpin shape descriptors, one at a time.

results/tables/scalar_ablation.csv was quoted in the README but had no script
behind it: it was produced ad hoc and committed, so the claim could not be
regenerated. This reproduces it, alongside run_feature_families.py, which does
the same thing for whole families rather than single columns.

The point of the table is the gap between the two. Removing the single most
valuable descriptor costs about 0.006; removing all twelve costs about 0.029.
They are not twelve independent facts. Folding energy, GC fraction and pair
count all partly answer "how structured is this molecule", so when one goes the
others reconstruct most of it. Individually redundant, collectively decisive --
which is also why feature importance would have been the wrong instrument here.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, load_proteins  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.models import lgbm_fit_predict  # noqa: E402
from a51_rna_binding.evaluate import run_split  # noqa: E402

# the twelve aggregate shape descriptors, as features.py names them
SCALARS = ["len", "mfe", "mfe_per_nt", "loop_len", "n_pairs", "n_bulge",
           "gc_frac", "loop_A", "loop_C", "loop_G", "loop_U", "has_loop"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*",
                    default=["S1_site", "S2_cluster", "S3_edit_shell"])
    ap.add_argument("--out", default="results/tables/scalar_ablation.csv")
    args = ap.parse_args()

    df = load_interactions()
    X, names = R.build(df, "L1_structure", {"rbp_table": load_proteins()},
                       protein_mode="columns")
    X = np.asarray(X)
    base = np.array([n.split("*")[0] for n in names])
    splits = all_splits(df)

    missing = [s for s in SCALARS if s not in set(base)]
    if missing:
        raise SystemExit(f"descriptors absent from the feature matrix: {missing}")

    def score(cols) -> list[float]:
        out = []
        for s in args.splits:
            # run_split passes the site grouping, so the inner early-stopping
            # slice is held out by site rather than by row
            r = run_split(lgbm_fit_predict(), X[:, cols], df, splits[s], n_boot=0)
            sc = r["pooled"] or list(r["per_fold"].values())[0]
            out.append(sc.pearson)
        return out

    allc = np.arange(X.shape[1])
    full = score(allc)
    print(f"full L1 ({len(allc)} columns): "
          + "  ".join(f"{s}={v:.4f}" for s, v in zip(args.splits, full)), flush=True)

    rows = []
    for feat in SCALARS:
        cols = allc[base != feat]
        got = score(cols)
        loss = [f - g for f, g in zip(full, got)]
        rows.append({"feature": feat,
                     "loss_S1": loss[0], "loss_S2": loss[1], "loss_S3": loss[2],
                     "moyenne": float(np.mean(loss))})
        print(f"  without {feat:<12} n={len(cols):>4d}  "
              + "  ".join(f"loss {s}={l:+.4f}" for s, l in zip(args.splits, loss)),
              flush=True)

    out = pd.DataFrame(rows).sort_values("moyenne", ascending=False)
    dest = ROOT / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(f"\nwrote {dest}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
