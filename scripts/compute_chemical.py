"""Cache RibonanzaNet chemical-reactivity features for every unique site."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions  # noqa: E402
from a51_rna_binding.chemical import predict_reactivity, reactivity_features  # noqa: E402


def main() -> None:
    df = load_interactions()
    uniq = df.drop_duplicates("site")[["site", "structure"]].reset_index(drop=True)
    seqs = uniq["site"].tolist()
    structs = uniq["structure"].tolist()
    print(f"predicting chemical reactivity for {len(seqs)} sites")
    t = time.time()
    dms, a23, ss = predict_reactivity(seqs)
    print(f"  done in {time.time()-t:.0f}s")

    M, names = reactivity_features(seqs, structs, dms, a23, ss)
    index = {s: i for i, s in enumerate(seqs)}
    X = M[df["site"].map(index).to_numpy()]

    out = ROOT / "cache/chemical.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, names=np.array(names, dtype=object))
    print(f"wrote {out}  shape={X.shape}")

    # sanity: the loop should read as more accessible than the stem
    li = names.index("dms_loop_minus_stem")
    ai = names.index("a23_loop_minus_stem")
    print(f"\nmean DMS loop-minus-stem: {M[:, li].mean():+.4f}")
    print(f"mean 2A3 loop-minus-stem: {M[:, ai].mean():+.4f}")
    print("(both should be positive: loops are unpaired and therefore reactive)")


if __name__ == "__main__":
    main()
