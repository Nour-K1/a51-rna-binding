"""Loading, label transformation and the replicate noise ceiling.

The raw ``rscore`` has a heavy negative tail (min ~ -249) which is assay noise,
not signal: below roughly zero the reporter is simply not repressed and the
magnitude carries little information.  Clipping the label at CLIP_LO reproduces
the replicate agreement of r = 0.76 published by Katz et al. (raw gives 0.636),
which is what makes that published figure a usable ceiling for our benchmark.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Label handling ------------------------------------------------------------
CLIP_LO = -20.0  # chosen because it reproduces the published replicate r = 0.76
BINDER_THRESHOLD = 3.5  # "strong binder" per the problem statement

# Columns that must never reach a feature matrix.  ``design_class`` is prefixed
# with the protein the site was designed against (ms2_/pp7_/qb_), so it leaks
# design intent; the id columns are nuisance identifiers.
LEAKY_COLUMNS = (
    "design_class",
    "aptamer_id",
    "variant_id",
    "replicate_group",
    "rscore",
    "edit_dist_pp7",
    "edit_dist_ms2",
    "edit_dist_qb",
)

PROTEINS = ("MS2", "PP7", "Qb")
COGNATE_EDIT_COL = {"PP7": "edit_dist_pp7", "MS2": "edit_dist_ms2", "Qb": "edit_dist_qb"}

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


def project_root() -> Path:
    return REPO_ROOT


def load_interactions(path: str | Path | None = None) -> pd.DataFrame:
    """Load interactions.csv and attach derived label / grouping columns."""
    path = Path(path) if path is not None else DATA_DIR / "interactions.csv"
    df = pd.read_csv(path)

    # Null suffix is a real category (no suffix), not a missing value.
    df["suffix"] = df["suffix"].fillna("")

    df["y"] = np.clip(df["rscore"].to_numpy(dtype=float), CLIP_LO, None)
    df["y_raw"] = df["rscore"].astype(float)
    df["binder"] = (df["rscore"] > BINDER_THRESHOLD).astype(int)

    # Edit distance to the *cognate* wild-type site for this row's protein.
    cog = np.empty(len(df), dtype=float)
    for protein, col in COGNATE_EDIT_COL.items():
        mask = (df["rbp"] == protein).to_numpy()
        cog[mask] = df.loc[mask, col].to_numpy(dtype=float)
    df["cognate_edit_dist"] = cog

    # Which wild-type scaffold the variant was derived from (for split building
    # only -- never a feature).
    df["designed_for"] = df["design_class"].str.split("_").str[0]

    # Grouping key: the RNA site. 97% of rows share a site with another row.
    df["site"] = df["aptamer_rna"]

    return df


def load_proteins(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path is not None else DATA_DIR / "RBPs.csv"
    return pd.read_csv(path)


# Noise ceiling -------------------------------------------------------------
@dataclass
class NoiseCeiling:
    pearson: float
    spearman: float
    n_pairs: int
    ci_low: float
    ci_high: float

    def __str__(self) -> str:  # pragma: no cover - presentation only
        return (
            f"noise ceiling r = {self.pearson:.3f} "
            f"[{self.ci_low:.3f}, {self.ci_high:.3f}] (n={self.n_pairs} replicate pairs)"
        )


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def replicate_pairs(df: pd.DataFrame, clip: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """First two measurements of each replicate group, as paired arrays."""
    sub = df[df["replicate_group"].notna()]
    xs, ys = [], []
    for _, grp in sub.groupby("replicate_group", sort=True):
        vals = grp["rscore"].to_numpy(dtype=float)
        if vals.size >= 2:
            xs.append(vals[0])
            ys.append(vals[1])
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if clip:
        x = np.clip(x, CLIP_LO, None)
        y = np.clip(y, CLIP_LO, None)
    return x, y


def noise_ceiling(
    df: pd.DataFrame, clip: bool = True, n_boot: int = 2000, seed: int = 0
) -> NoiseCeiling:
    """Replicate-agreement ceiling with a bootstrap CI.

    Only 55 replicate pairs exist, so the point estimate is thin: always report
    the interval alongside it.
    """
    x, y = replicate_pairs(df, clip=clip)
    point = _pearson(x, y)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    n = x.size
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = _pearson(x[idx], y[idx])
    boots = boots[np.isfinite(boots)]
    lo, hi = np.percentile(boots, [2.5, 97.5])

    xr = pd.Series(x).rank().to_numpy()
    yr = pd.Series(y).rank().to_numpy()
    return NoiseCeiling(
        pearson=point,
        spearman=_pearson(xr, yr),
        n_pairs=int(n),
        ci_low=float(lo),
        ci_high=float(hi),
    )
