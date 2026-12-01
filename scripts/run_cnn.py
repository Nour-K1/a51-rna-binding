"""Train the 1D CNN baseline and score it on the same splits.

Two questions at once:
  1. How does the reference architecture for sequence-to-function prediction
     compare with gradient boosting on loop-anchored features? Katz et al. used
     deep networks and reached r ~ 0.5, so this is the honest like-for-like.
  2. Does the CNN benefit from structure the way the trees do? Run it with
     --no-structure for sequence only, and with structure channels, to find out.
  3. It also fills the capacity gap in our leakage dose-response, which until
     now jumped from boosting straight to a graph network.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, noise_ceiling  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding.features import protein_onehot  # noqa: E402
from a51_rna_binding.cnn import CnnConfig, encode, fit_predict_fold  # noqa: E402
from a51_rna_binding.evaluate import score_predictions, results_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*",
                    default=["S0_row_random", "S1_site", "S2_cluster", "S3_edit_shell"])
    ap.add_argument("--max-folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--no-structure", action="store_true",
                    help="sequence only: the plain deep-net baseline")
    ap.add_argument("--protein-mode", default="onehot", choices=["onehot", "none"],
                    help="'none' zeroes the protein block: the honest LOPO baseline")
    ap.add_argument("--out", default="results/tables/cnn.csv")
    args = ap.parse_args()

    df = load_interactions()
    ceil = noise_ceiling(df)
    print(f"{ceil}\n")

    uniq = df.drop_duplicates("aptamer_rna")
    seqs = uniq["aptamer_rna"].tolist()
    code = {s: i for i, s in enumerate(seqs)}
    use_struct = not args.no_structure
    graphs = encode(seqs, uniq["structure"].tolist(), use_structure=use_struct)
    seq_code = df["aptamer_rna"].map(code).to_numpy()
    print(f"encoded {len(seqs)} sites, padded length {graphs[0].shape[2]}, "
          f"structure channels: {use_struct}")

    P, _ = protein_onehot(df["rbp"].tolist())
    if args.protein_mode == "none":
        # a one-hot cannot transfer to an unseen protein by construction; zeroing
        # it makes the model protein-agnostic, which is the fair LOPO comparison
        P = np.zeros_like(P)
    y = df["y"].to_numpy().astype(np.float32)
    y_raw, binder = df["y_raw"].to_numpy(), df["binder"].to_numpy()

    cfg = CnnConfig(channels=args.hidden, layers=args.layers, epochs=args.epochs,
                    use_structure=use_struct)
    splits = all_splits(df)
    rows = []
    for sname in args.splits:
        split = splits[sname]
        folds = list(zip(split.fold_names, split.folds))[: args.max_folds]
        print(f"\n=== {sname} ({len(folds)} of {len(split)} folds) ===", flush=True)
        oof_p, oof_i = [], []
        for fname, (tr, te) in folds:
            t = time.time()
            pred = fit_predict_fold(tr, te, seq_code, graphs, P, y, cfg)
            oof_p.append(pred)
            oof_i.append(te)
            sc = score_predictions(y[te], y_raw[te], binder[te], pred, n_boot=0)
            print(f"  {fname}: r={sc.pearson:.4f} auprc={sc.auprc:.3f} [{time.time()-t:.0f}s]",
                  flush=True)
        idx, pred = np.concatenate(oof_i), np.concatenate(oof_p)
        sc = score_predictions(y[idx], y_raw[idx], binder[idx], pred, n_boot=300)
        rows.append({"split": sname, "honest": split.honest, "pooled": sc,
                     "per_fold": {}, "rung": "CNN_sequence" if args.no_structure
                     else "CNN_structure", "model": f"cnn/{args.protein_mode}"})
        print(f"  POOLED r={sc.pearson:.4f} ({100*sc.frac_ceiling(ceil.pearson):.0f}% of ceiling)"
              f" rho={sc.spearman:.3f} auprc={sc.auprc:.3f}", flush=True)

    table = results_table(rows, ceil.pearson)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\nwrote {out}\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
