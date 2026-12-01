"""The ablation ladder: each rung adds one source of information.

Every rung is interacted with the protein one-hot, so a single shared fit can
still give each coat protein its own weight on every RNA feature.  That keeps
the rungs comparable and is also what makes leave-one-protein-out possible at
all: a per-protein model has nothing to say about a protein it never saw.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import (
    kmer_features, positional_onehot, structural_features, protein_onehot, interact,
    structural_features_plus, wt_alignment_features,
)

RUNGS = {
    "L0_sequence": "k-mer counts (k=1-4) + 5'-anchored one-hot -- in-data baseline",
    "L1_structure": "L0 + loop-anchored one-hot, pair identity by distance, hairpin geometry",
    "L1_structure_only": "loop-anchored structure alone, without L0",
    "L1b_structure_plus": "L1 + loop-anchored dinucleotides, bulge geometry, helix decomposition",
    "L1c_wt_align": "L1b + loop-aligned mismatch profile vs each wild type (NOT valid on S3)",
    "L2_ensemble": "L1 + ViennaRNA ensemble terms (outside: a folding model)",
    "L2b_full": "L1b + ensemble (best structural stack)",
    "L4_chemical": "L1 + RibonanzaNet predicted chemical reactivity (outside: an experimental prior)",
    "L4_chemical_only": "chemical reactivity alone",
    "L4_full": "L1 + ensemble + chemical reactivity",
    "L3_rnalm": "L1 + frozen RNA language model embeddings (outside: pretrained weights)",
    "L3_rnalm_only": "RNA language model embeddings alone",
    "L2_L3": "L1 + ensemble + language model embeddings",
}


def base_blocks(df: pd.DataFrame, rung: str, extra: dict | None = None) -> tuple[np.ndarray, list[str]]:
    """Assemble the RNA-side feature block for a rung (before protein interaction)."""
    extra = extra or {}
    seqs = df["aptamer_rna"].tolist()
    blocks, names = [], []

    def add(X, nm):
        blocks.append(np.asarray(X, dtype=np.float32))
        names.extend(nm)

    STRUCT_PLUS = ("L1b_structure_plus", "L1c_wt_align", "L2b_full", "L3b_full")
    CHEM = ("L4_chemical", "L4_chemical_only", "L4_full")
    want_l0 = rung in (
        "L0_sequence", "L1_structure", "L2_ensemble", "L3_rnalm", "L2_L3",
        "L4_chemical", "L4_full",
    ) + STRUCT_PLUS
    want_struct = rung in (
        "L1_structure", "L1_structure_only", "L2_ensemble", "L3_rnalm", "L2_L3",
        "L4_chemical", "L4_full",
    ) + STRUCT_PLUS

    if want_l0:
        add(*kmer_features(seqs))
        add(*positional_onehot(seqs))
    if want_struct:
        add(*structural_features(seqs, df["structure"].tolist(), df["mfe"].to_numpy()))
    if rung in STRUCT_PLUS:
        add(*structural_features_plus(seqs, df["structure"].tolist(), df["mfe"].to_numpy()))
    if rung == "L1c_wt_align":
        if "rbp_table" not in extra:
            raise ValueError("L1c_wt_align needs extra['rbp_table']")
        add(*wt_alignment_features(seqs, df["structure"].tolist(), extra["rbp_table"]))
    if rung in ("L2_ensemble", "L2_L3", "L2b_full", "L3b_full", "L4_full"):
        X, nm = extra["ensemble"]
        add(X, nm)
    if rung in CHEM:
        if "chemical" not in extra:
            raise ValueError(f"{rung} needs extra['chemical'] (run scripts/compute_chemical.py)")
        add(*extra["chemical"])
    if rung in ("L3_rnalm", "L3_rnalm_only", "L2_L3", "L3b_full"):
        X, nm = extra["rnalm"]
        add(X, nm)

    if not blocks:
        raise ValueError(f"unknown rung {rung!r}")
    return np.hstack(blocks), names


def build(
    df: pd.DataFrame, rung: str, extra: dict | None = None,
    protein_mode: str = "onehot", protein_block: tuple | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Full design matrix.

    protein_mode:
      "onehot"  protein main effects + (RNA features x protein one-hot).
                Cannot transfer to an unseen protein: every column belonging to a
                held-out protein is identically zero in training, so leave-one-
                protein-out necessarily yields a constant prediction.
      "columns" RNA features with the protein one-hot appended but NOT interacted.
                Correct for trees, which construct interactions themselves; the
                interacted form just triples the width for nothing.
      "none"    RNA features only, protein ignored.  This is the honest LOPO
                baseline -- it learns what makes a site bind *anything*.
      "descriptor"  protein represented by a supplied embedding block, which can
                be evaluated at a protein never seen in training.
    """
    base, names = base_blocks(df, rung, extra)

    if protein_mode == "none":
        return base.astype(np.float32), names

    if protein_mode == "columns":
        P, pnames = protein_onehot(df["rbp"].tolist())
        return np.hstack([base, P]).astype(np.float32), names + list(pnames)

    if protein_mode == "descriptor":
        if protein_block is None:
            raise ValueError("protein_mode='descriptor' needs protein_block")
        P, pnames = protein_block
        P = np.asarray(P, dtype=np.float32)
    else:
        P, pnames = protein_onehot(df["rbp"].tolist())

    X = np.hstack([P, interact(base, P)]).astype(np.float32)
    full_names = list(pnames) + [f"{n}*{p}" for n in names for p in pnames]
    return X, full_names
