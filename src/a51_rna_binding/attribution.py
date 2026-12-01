"""In-silico mutagenesis, reported in loop-anchored coordinates.

Every position of a site is mutated to each of the three other bases and the
change in predicted rscore is recorded.  The secondary structure is held fixed
at the designed fold, so the question asked is specifically "does the *identity*
of the base at this position in the fold matter", separate from "does changing
this base refold the hairpin".  Those are different claims and mixing them makes
the result uninterpretable.

The validation is biological: the loop and the bulge should dominate, and stem
positions should matter mainly through whether they pair at all.  If stems
dominate, suspect a feature bug before believing the result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import BASES, loop_offsets


def mutant_frame(df: pd.DataFrame, n_sites: int = 1500, seed: int = 0
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a frame of every single-base mutant of a sample of measured rows."""
    rng = np.random.default_rng(seed)
    sample = df.sample(n=min(n_sites, len(df)), random_state=int(rng.integers(1 << 31)))

    records = []
    for row_id, row in enumerate(sample.itertuples()):
        seq = row.aptamer_rna
        off = loop_offsets(row.structure)
        for pos, wt_base in enumerate(seq):
            for alt in BASES:
                if alt == wt_base:
                    continue
                records.append({
                    "row_id": row_id,
                    "rbp": row.rbp,
                    "aptamer_rna": seq[:pos] + alt + seq[pos + 1:],
                    "structure": row.structure,
                    "mfe": row.mfe,
                    "pos": pos,
                    "offset": int(off[pos]),
                    "wt_base": wt_base,
                    "alt_base": alt,
                    "is_loop": bool(off[pos] == 0),
                })
    mut = pd.DataFrame.from_records(records)

    wt = sample[["aptamer_rna", "structure", "mfe", "rbp"]].copy()
    wt["row_id"] = np.arange(len(sample))
    return mut, wt


def summarise(mut: pd.DataFrame, delta: np.ndarray) -> pd.DataFrame:
    """Mean |delta| by loop-anchored offset and protein."""
    out = mut.copy()
    out["delta"] = delta
    out["abs_delta"] = np.abs(delta)
    g = (out.groupby(["rbp", "offset"])
            .agg(mean_abs_delta=("abs_delta", "mean"),
                 mean_delta=("delta", "mean"),
                 n=("delta", "size"))
            .reset_index())
    return g


def region_summary(mut: pd.DataFrame, delta: np.ndarray) -> pd.DataFrame:
    out = mut.copy()
    out["abs_delta"] = np.abs(delta)
    out["region"] = np.where(out["is_loop"], "loop", "stem")
    return (out.groupby(["rbp", "region"])
               .agg(mean_abs_delta=("abs_delta", "mean"), n=("abs_delta", "size"))
               .reset_index())
