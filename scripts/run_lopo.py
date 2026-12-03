"""Cross-protein generalisation: can a model predict a coat protein it never saw?

Three protein representations are compared on the same splits:
  onehot      the conventional choice -- provably cannot transfer
  none        protein ignored; learns what binds *anything*
  descriptor  amino-acid composition, so an unseen protein still has coordinates
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, load_proteins, noise_ceiling  # noqa: E402
from a51_rna_binding.splits import split_lopo, split_lopo_strict  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.features import protein_descriptors  # noqa: E402
from a51_rna_binding.models import lgbm_fit_predict  # noqa: E402
from a51_rna_binding.evaluate import run_split, results_table  # noqa: E402


def main() -> None:
    df = load_interactions()
    rbp_table = load_proteins()
    ceil = noise_ceiling(df)
    print(f"{ceil}\n")

    desc = protein_descriptors(df["rbp"].tolist(), rbp_table)
    rung = "L2_ensemble"
    extra = {}
    z = np.load(ROOT / "cache/ensemble.npz", allow_pickle=True)
    extra["ensemble"] = (z["X"], list(z["names"]))

    configs = [
        ("onehot", dict(protein_mode="columns")),
        ("none", dict(protein_mode="none")),
        ("descriptor", dict(protein_mode="descriptor", protein_block=desc)),
    ]
    splits = [split_lopo(df), split_lopo_strict(df)]

    rows = []
    for label, kw in configs:
        X, _ = R.build(df, rung, extra, **kw)
        print(f"protein representation = {label:11s} ({X.shape[1]} features)")
        for split in splits:
            # run_split passes the site grouping, so early stopping is
            # validated on sites held out from the fitting half
            res = run_split(lgbm_fit_predict(), X, df, split, n_boot=300)
            res["rung"], res["model"] = rung, f"lgbm/{label}"
            rows.append(res)
            for fn, sc in res["per_fold"].items():
                flag = "  DEGENERATE (constant prediction)" if sc.degenerate else ""
                print(f"   {split.name:16s}{fn:7s} r={sc.pearson:7.4f} "
                      f"({100*sc.frac_ceiling(ceil.pearson):5.1f}% of ceiling) "
                      f"auprc={sc.auprc:.3f}{flag}")
        print()

    table = results_table(rows, ceil.pearson)
    out = ROOT / "results/tables/lopo.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
