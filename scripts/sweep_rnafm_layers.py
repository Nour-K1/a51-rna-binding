"""Which RNA-FM layer should we have used?

Our negative result on RNA-FM rests on one choice I never examined: I took
`last_hidden_state` and nothing else. For masked-language models the final layer
is specialised for the pretraining objective, and intermediate layers are
routinely better for downstream transfer. Testing one layer out of twelve and
concluding the model is useless is not a fair test.

This sweeps every layer with the same pooling and the same ridge probe, on the
same split. If an intermediate layer clearly beats the last one, the RNA-FM
negative needs revising and we say so.

Also sweeps PCA width, because compressing ~9,000 dimensions to 128 was a second
unexamined choice.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions  # noqa: E402
from a51_rna_binding.splits import split_site  # noqa: E402
from a51_rna_binding.embed import pool_embeddings  # noqa: E402
from a51_rna_binding.features import protein_onehot, interact  # noqa: E402
from a51_rna_binding.models import ridge_cv_fit_predict  # noqa: E402
from a51_rna_binding.evaluate import run_split  # noqa: E402


def all_layer_states(seqs, model_name="multimolecule/rnafm", batch_size=64):
    """Per-residue states from every layer, as a list indexed by layer."""
    import torch
    from a51_rna_binding.embed import _device, _load

    device = _device()
    tok, model = _load(model_name)
    model = model.to(device).eval()

    max_len = max(len(s) for s in seqs)
    n_layers = model.config.num_hidden_layers
    hidden = model.config.hidden_size
    out = [np.zeros((len(seqs), max_len, hidden), dtype=np.float32)
           for _ in range(n_layers + 1)]

    with torch.no_grad():
        for start in range(0, len(seqs), batch_size):
            chunk = seqs[start : start + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            res = model(**enc, output_hidden_states=True)
            for li, hs in enumerate(res.hidden_states):
                h = hs.float().cpu().numpy()
                for j, s in enumerate(chunk):
                    out[li][start + j, : len(s)] = h[j, 1 : len(s) + 1]
            if start % (batch_size * 20) == 0:
                print(f"  {start}/{len(seqs)}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--components", type=int, nargs="*", default=[128])
    ap.add_argument("--out", default="results/tables/rnafm_layers.csv")
    args = ap.parse_args()

    df = load_interactions()
    uniq = df.drop_duplicates("site")[["site", "structure"]].reset_index(drop=True)
    seqs, structs = uniq["site"].tolist(), uniq["structure"].tolist()
    index = {s: i for i, s in enumerate(seqs)}
    row_of_site = df["site"].map(index).to_numpy()

    print(f"extracting all layers for {len(seqs)} sites")
    t = time.time()
    layers = all_layer_states(seqs)
    print(f"  done in {time.time()-t:.0f}s, {len(layers)} layers\n")

    split = split_site(df)
    P, _ = protein_onehot(df["rbp"].tolist())

    print(f"{'layer':>6}{'pcs':>6}{'S1 r':>10}")
    rows = []
    for li, per_res in enumerate(layers):
        for nc in args.components:
            Z, _ = pool_embeddings(per_res, seqs, structs, n_components=nc)
            X = np.hstack([P, interact(Z[row_of_site], P)]).astype(np.float32)
            r = run_split(ridge_cv_fit_predict(), X, df, split, n_boot=0)["pooled"]
            rows.append({"layer": li, "n_components": nc, "pearson": round(r.pearson, 4),
                         "auprc": round(r.auprc, 4)})
            print(f"{li:>6}{nc:>6}{r.pearson:>10.4f}", flush=True)

    t = pd.DataFrame(rows)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    best = t.loc[t["pearson"].idxmax()]
    last = t[t["layer"] == t["layer"].max()]["pearson"].max()
    print(f"\nbest: layer {int(best['layer'])} at {best['pearson']:.4f}")
    print(f"last layer (what we used): {last:.4f}   difference {best['pearson']-last:+.4f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
