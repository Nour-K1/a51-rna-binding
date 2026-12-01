"""Run the ablation ladder across every split and write results/tables/ablation.csv."""
from __future__ import annotations

import argparse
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
from a51_rna_binding.models import ridge_cv_fit_predict, gbm_fit_predict, lgbm_fit_predict  # noqa: E402
from a51_rna_binding.evaluate import run_split, results_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", nargs="*", default=["L0_sequence", "L1_structure", "L1_structure_only"])
    ap.add_argument("--models", nargs="*", default=["ridge"])
    ap.add_argument("--out", default="results/tables/ablation.csv")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--rnalm-cache", default="cache/rnalm.npz",
                    help="which language-model embedding cache to use")
    ap.add_argument("--protein-mode", default="auto",
                    help="onehot | columns | none | auto (columns for trees, onehot for ridge)")
    args = ap.parse_args()

    df = load_interactions()
    ceil = noise_ceiling(df)
    print(f"{ceil}\n")

    splits = all_splits(df)
    extra: dict = {"rbp_table": load_proteins()}
    for name, path in (("ensemble", "cache/ensemble.npz"), ("rnalm", args.rnalm_cache),
                       ("chemical", "cache/chemical.npz")):
        p = ROOT / path
        if p.exists():
            z = np.load(p, allow_pickle=True)
            extra[name] = (z["X"], list(z["names"]))

    model_fns = {"ridge": ridge_cv_fit_predict(), "gbm": gbm_fit_predict(),
                 "lgbm": lgbm_fit_predict()}
    rows = []
    for rung in args.rungs:
        for mname in args.models:
            mode = args.protein_mode
            if mode == "auto":
                mode = "columns" if mname in ("gbm", "lgbm") else "onehot"
            t0 = time.time()
            X, names = R.build(df, rung, extra, protein_mode=mode)
            print(f"{rung} [{mname}, protein={mode}]: {X.shape[1]} features "
                  f"({time.time()-t0:.1f}s) -- {R.RUNGS.get(rung,'')}")
            for sname, split in splits.items():
                t = time.time()
                res = run_split(model_fns[mname], X, df, split, n_boot=args.n_boot)
                res["rung"], res["model"], res["protein_mode"] = rung, mname, mode
                rows.append(res)
                p = res["pooled"]
                if p is not None:
                    flag = " DEGENERATE" if p.degenerate else ""
                    print(f"   {sname:14s} r={p.pearson:.4f} "
                          f"({100*p.frac_ceiling(ceil.pearson):.0f}% of ceiling) "
                          f"rho={p.spearman:.3f} auprc={p.auprc:.3f} [{time.time()-t:.0f}s]{flag}")
                else:
                    for fn, sc in res["per_fold"].items():
                        flag = " DEGENERATE (constant prediction)" if sc.degenerate else ""
                        print(f"   {sname:9s}{fn:7s} r={sc.pearson:.4f} "
                              f"({100*sc.frac_ceiling(ceil.pearson):.0f}%) "
                              f"auprc={sc.auprc:.3f}{flag}")
            print()

    table = results_table(rows, ceil.pearson)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"wrote {out}  ({len(table)} rows)")


if __name__ == "__main__":
    main()
