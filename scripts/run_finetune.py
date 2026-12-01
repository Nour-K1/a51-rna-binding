"""Fine-tune an RNA language model end to end and score it on the same splits.

Tests the falsifier attached to our frozen-embedding negative result.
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

from a51_rna_binding.data import load_interactions, noise_ceiling  # noqa: E402
from a51_rna_binding.splits import all_splits  # noqa: E402
from a51_rna_binding.features import protein_onehot  # noqa: E402
from a51_rna_binding.finetune import (  # noqa: E402
    FineTuneConfig, encode_sequences, fit_predict_fold, pick_device,
)
from a51_rna_binding.evaluate import score_predictions, results_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="multimolecule/rnafm")
    ap.add_argument("--splits", nargs="*", default=["S1_site", "S2_cluster"])
    ap.add_argument("--max-folds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr-encoder", type=float, default=2e-5)
    ap.add_argument("--device", default=None, help="mps | cpu | cuda")
    ap.add_argument("--trainable-layers", type=int, default=0,
                    help="0 = full encoder; N = only the top N transformer blocks")
    ap.add_argument("--out", default="results/tables/finetune.csv")
    args = ap.parse_args()

    df = load_interactions()
    ceil = noise_ceiling(df)
    print(f"{ceil}\ndevice: {pick_device(args.device)}  model: {args.model}\n")

    seqs = df["aptamer_rna"].drop_duplicates().tolist()
    code = {s: i for i, s in enumerate(seqs)}
    seq_code = df["aptamer_rna"].map(code).to_numpy()
    ids, attn, nt = encode_sequences(seqs, args.model)
    print(f"tokenised {len(seqs)} unique sites -> {tuple(ids.shape)}")

    P, _ = protein_onehot(df["rbp"].tolist())
    y = df["y"].to_numpy().astype(np.float32)
    y_raw = df["y_raw"].to_numpy()
    binder = df["binder"].to_numpy()

    cfg = FineTuneConfig(
        model_name=args.model, epochs=args.epochs,
        batch_size=args.batch_size, lr_encoder=args.lr_encoder,
        trainable_layers=args.trainable_layers, device=args.device,
    )

    splits = all_splits(df)
    rows = []
    for sname in args.splits:
        split = splits[sname]
        folds = list(zip(split.fold_names, split.folds))[: args.max_folds]
        print(f"\n=== {sname} ({len(folds)} of {len(split)} folds) ===")
        oof_pred, oof_idx = [], []
        for fname, (tr, te) in folds:
            t = time.time()
            print(f"  {fname}: train={len(tr)} test={len(te)}", flush=True)
            pred = fit_predict_fold(tr, te, seq_code, ids, attn, nt, P, y, cfg)
            oof_pred.append(pred)
            oof_idx.append(te)
            sc = score_predictions(y[te], y_raw[te], binder[te], pred, n_boot=0)
            print(f"    fold r={sc.pearson:.4f}  auprc={sc.auprc:.3f}  [{time.time()-t:.0f}s]",
                  flush=True)

        idx = np.concatenate(oof_idx)
        pred = np.concatenate(oof_pred)
        sc = score_predictions(y[idx], y_raw[idx], binder[idx], pred, n_boot=300)
        rows.append({
            "split": sname, "honest": split.honest, "pooled": sc, "per_fold": {},
            "rung": "L3_finetuned", "model": args.model,
        })
        print(f"  POOLED r={sc.pearson:.4f} ({100*sc.frac_ceiling(ceil.pearson):.0f}% of ceiling)"
              f"  rho={sc.spearman:.3f}  auprc={sc.auprc:.3f}  CI{sc.pearson_lo:.3f}-{sc.pearson_hi:.3f}")

    table = results_table(rows, ceil.pearson)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"\nwrote {out}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
