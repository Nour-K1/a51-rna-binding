"""In-silico mutagenesis: which positions in the fold decide binding, per protein.

This doubles as a correctness check on the whole feature pipeline.  The biology
is known -- loop and bulge identity decide binding, stem positions mostly matter
through whether they pair -- so if the attribution does not recover that, the
features are wrong rather than the biology being surprising.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.attribution import mutant_frame, summarise, region_summary  # noqa: E402
from a51_rna_binding.models import _inner_split  # noqa: E402


def main() -> None:
    rung = "L1_structure"  # structure-aware but no ensemble, so mutants need no refolding
    df = load_interactions()

    print("training attribution model on all measured rows")
    X, _ = R.build(df, rung, protein_mode="columns")

    # Trained once on everything: this is an interpretation of the fitted model,
    # not a generalisation estimate, so no outer split is needed. The inner
    # early-stopping slice is still grouped by site, for the same reason as
    # everywhere else -- a row-random one would put the same site in both halves
    # -- and so that this is an interpretation of the same model the rest of the
    # repository reports, rather than a slightly differently grown one.
    import lightgbm as lgb
    y_all = df["y"].to_numpy()
    val, sub = _inner_split(len(X), df["site"].to_numpy(), seed=0)
    model = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.06, num_leaves=31,
                              random_state=0, n_jobs=-1, verbose=-1)
    model.fit(X[sub], y_all[sub], eval_set=[(X[val], y_all[val])],
              callbacks=[lgb.early_stopping(80, verbose=False),
                         lgb.log_evaluation(0)])

    print("building single-base mutants")
    mut, wt = mutant_frame(df, n_sites=1200)
    print(f"  {len(mut)} mutants from {len(wt)} sites")

    Xm, _ = R.build(mut, rung, protein_mode="columns")
    pred_mut = model.predict(Xm)

    wt_lookup = wt.set_index("row_id")
    wt_seqs = wt_lookup.loc[mut["row_id"], "aptamer_rna"].to_numpy()
    wt_rows = pd.DataFrame({
        "aptamer_rna": wt_seqs,
        "structure": wt_lookup.loc[mut["row_id"], "structure"].to_numpy(),
        "mfe": wt_lookup.loc[mut["row_id"], "mfe"].to_numpy(),
        "rbp": mut["rbp"].to_numpy(),
    })
    Xw, _ = R.build(wt_rows, rung, protein_mode="columns")
    pred_wt = model.predict(Xw)

    delta = pred_mut - pred_wt

    by_offset = summarise(mut, delta)
    by_region = region_summary(mut, delta)

    out = ROOT / "results/tables"
    out.mkdir(parents=True, exist_ok=True)
    by_offset.to_csv(out / "attribution_by_offset.csv", index=False)
    by_region.to_csv(out / "attribution_by_region.csv", index=False)

    print("\nmean |change in predicted rscore| by region:")
    piv = by_region.pivot(index="rbp", columns="region", values="mean_abs_delta")
    piv["loop/stem"] = piv["loop"] / piv["stem"]
    print(piv.round(3).to_string())

    # Extreme offsets exist only in the handful of longest hairpins, so without a
    # support floor the "top positions" are just the smallest samples.
    MIN_N = 200
    print(f"\ntop positions by loop-anchored offset (0 = loop interior, n >= {MIN_N}):")
    supported = by_offset[by_offset.n >= MIN_N]
    for rbp in ("MS2", "PP7", "Qb"):
        sub = supported[supported.rbp == rbp].nlargest(5, "mean_abs_delta")
        pretty = ", ".join(f"{int(r.offset):+d}:{r.mean_abs_delta:.2f} (n={int(r.n)})"
                           for r in sub.itertuples())
        print(f"  {rbp:4s} {pretty}")
    print(f"\nwrote {out}/attribution_by_offset.csv")


if __name__ == "__main__":
    main()
