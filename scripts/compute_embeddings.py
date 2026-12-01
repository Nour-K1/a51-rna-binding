"""Embed every unique site with an RNA language model and cache pooled features."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions  # noqa: E402
from a51_rna_binding.embed import embed_sequences, pool_embeddings, DEFAULT_MODEL  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--context", action="store_true",
                    help="embed prefix+aptamer+suffix instead of the bare aptamer")
    ap.add_argument("--out", default="cache/rnalm.npz")
    ap.add_argument("--components", type=int, default=128)
    args = ap.parse_args()

    df = load_interactions()
    uniq = (df.drop_duplicates("site")[["site", "structure", "prefix", "suffix"]]
              .reset_index(drop=True))

    seqs = uniq["site"].tolist()
    structures = uniq["structure"].tolist()
    if args.context:
        # flanks are given as DNA; the RNA model needs U
        pre = uniq["prefix"].fillna("").str.replace("T", "U").tolist()
        suf = uniq["suffix"].fillna("").str.replace("T", "U").tolist()
        embed_in = [p + s + x for p, s, x in zip(pre, seqs, suf)]
        offsets = [len(p) for p in pre]
    else:
        embed_in = seqs
        offsets = [0] * len(seqs)

    print(f"embedding {len(embed_in)} sites with {args.model} (context={args.context})")
    t = time.time()
    per_res = embed_sequences(embed_in, model_name=args.model)
    print(f"embedded in {time.time()-t:.0f}s, shape={per_res.shape}")

    # realign so index 0 is the first nucleotide of the aptamer itself
    if any(offsets):
        aligned = np.zeros((len(seqs), max(len(s) for s in seqs), per_res.shape[2]),
                           dtype=np.float32)
        for i, (o, s) in enumerate(zip(offsets, seqs)):
            aligned[i, : len(s)] = per_res[i, o : o + len(s)]
        per_res = aligned

    Z, names = pool_embeddings(per_res, seqs, structures, n_components=args.components)
    index = {s: i for i, s in enumerate(seqs)}
    X = Z[df["site"].map(index).to_numpy()]

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, names=np.array(names, dtype=object))
    print(f"wrote {out}  shape={X.shape}")


if __name__ == "__main__":
    main()
