"""Compute ViennaRNA ensemble features once per unique site and cache them."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions  # noqa: E402
from a51_rna_binding.biophysics import compute_for_sites, FEATURE_NAMES  # noqa: E402


def main() -> None:
    df = load_interactions()
    uniq = df.drop_duplicates("site")[["site", "structure"]].reset_index(drop=True)
    print(f"computing ensemble features for {len(uniq)} unique sites")
    t = time.time()
    M = compute_for_sites(uniq["site"].tolist(), uniq["structure"].tolist())
    print(f"done in {time.time()-t:.0f}s")

    index = {s: i for i, s in enumerate(uniq["site"].tolist())}
    X = M[df["site"].map(index).to_numpy()]

    out = ROOT / "cache/ensemble.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, names=np.array(FEATURE_NAMES, dtype=object))
    print(f"wrote {out}  shape={X.shape}")


if __name__ == "__main__":
    main()
