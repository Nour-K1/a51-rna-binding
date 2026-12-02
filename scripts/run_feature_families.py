"""Which structural feature family carries the gain?

Feature importance would be the obvious tool and the wrong one: these columns are
heavily collinear -- a one-hot, a k-mer count and a pair identity all encode the
same nucleotide -- and importance splits credit arbitrarily between correlated
inputs. Removing a family and measuring the loss is causal instead: it answers
"what would we lose without this", which is the question.

Each family is dropped from the full L1 set in turn, everything else held fixed.
"""
from __future__ import annotations

import re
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

FAMILIES = {
    "loop-anchored stem identity": r"^stem[+-]\d+_",
    "loop interior identity": r"^loop\d+_",
    "base-pair identity by depth": r"^pair_d\d+_",
    "hairpin geometry scalars": r"^(len|mfe|mfe_per_nt|loop_len|n_pairs|n_bulge|gc_frac|loop_[ACGU]|has_loop)$",
    "all structure (= L0)": r"^(stem[+-]\d+_|loop\d+_|pair_d\d+_|len$|mfe|loop_len|n_pairs|n_bulge|gc_frac|loop_[ACGU]$|has_loop)",
}


def main() -> None:
    df = load_interactions()
    X, names = R.build(df, "L1_structure", {"rbp_table": load_proteins()},
                       protein_mode="columns")
    X = np.asarray(X)
    base = np.array([n.split("*")[0] for n in names])
    y = df["y"].to_numpy()
    splits = all_splits(df)
    use = ["S1_site", "S2_cluster", "S3_edit_shell"]

    def score(cols):
        out = []
        for s in use:
            r = run_split(lgbm_fit_predict(), X[:, cols], df, splits[s], n_boot=0)
            sc = r["pooled"] or list(r["per_fold"].values())[0]
            out.append(sc.pearson)
        return out

    allc = np.arange(X.shape[1])
    full = score(allc)
    print(f"{'feature family':<32}{'n':>5}{'S1':>9}{'S2':>9}{'S3':>9}   loss when removed")
    print(f"{'FULL L1 (nothing removed)':<32}{len(allc):>5}"
          f"{full[0]:>9.4f}{full[1]:>9.4f}{full[2]:>9.4f}")
    rows = [{"family": "full L1", "n_removed": 0, "S1": round(full[0], 4),
             "S2": round(full[1], 4), "S3": round(full[2], 4)}]

    for label, pat in FAMILIES.items():
        rx = re.compile(pat)
        drop = np.array([bool(rx.match(b)) for b in base])
        keep = allc[~drop]
        s = score(keep)
        rows.append({"family": f"without {label}", "n_removed": int(drop.sum()),
                     "S1": round(s[0], 4), "S2": round(s[1], 4), "S3": round(s[2], 4),
                     "loss_S1": round(full[0] - s[0], 4),
                     "loss_S2": round(full[1] - s[1], 4),
                     "loss_S3": round(full[2] - s[2], 4)})
        print(f"{'without ' + label:<32}{int(drop.sum()):>5}"
              f"{s[0]:>9.4f}{s[1]:>9.4f}{s[2]:>9.4f}   "
              f"−{full[0]-s[0]:.4f} / −{full[1]-s[1]:.4f} / −{full[2]-s[2]:.4f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/tables/feature_families.csv", index=False)
    print(f"\nwrote {ROOT}/results/tables/feature_families.csv")


if __name__ == "__main__":
    main()
