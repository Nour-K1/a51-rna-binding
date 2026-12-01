"""ESM-2 embeddings for the three coat proteins.

This replaces the amino-acid composition descriptor, which failed badly: by
composition MS2 sits closer to PP7 than to Qbeta, inverting the real homology.
A protein language model should at least get the relationships right.

It cannot fix the deeper problem. There are three proteins, so any
representation is a three-point lookup and no amount of embedding quality makes
leave-one-protein-out a test of protein generalisation. What it can do is tell
us whether the geometry is right, which is checkable against sequence identity.
"""
from __future__ import annotations

import numpy as np

DEFAULT_ESM = "facebook/esm2_t12_35M_UR50D"


def esm_embeddings(
    names: list[str], seqs: list[str], model_name: str = DEFAULT_ESM, device: str | None = None
) -> tuple[np.ndarray, list[str]]:
    """Mean-pooled ESM-2 representation per protein, over real residues only."""
    import torch
    from transformers import AutoTokenizer, AutoModel

    from .finetune import pick_device

    device = device or pick_device()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    enc = tok(seqs, return_tensors="pt", padding=True)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        h = model(**enc).last_hidden_state

    # drop <cls>/<eos>/padding before pooling
    mask = enc["attention_mask"].clone()
    mask[:, 0] = 0
    for i, s in enumerate(seqs):
        mask[i, len(s) + 1 :] = 0
    m = mask.unsqueeze(-1).float()
    pooled = ((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy().astype(np.float32)

    dim = pooled.shape[1]
    return pooled, [f"esm{i}" for i in range(dim)]


def protein_matrix(
    rbps: list[str], rbp_table, model_name: str = DEFAULT_ESM, n_components: int = 8
) -> tuple[np.ndarray, list[str]]:
    """Per-row protein embedding block, reduced to a few components.

    With three distinct proteins the embedding has rank 3 at most, so carrying
    640 columns of it would be 637 columns of nothing.
    """
    names = rbp_table["name"].tolist()
    seqs = [str(s) for s in rbp_table["aa_seq"].tolist()]
    emb, _ = esm_embeddings(names, seqs, model_name)

    emb = emb - emb.mean(axis=0)
    k = min(n_components, len(names) - 1) if len(names) > 1 else 1
    _, _, Vt = np.linalg.svd(emb, full_matrices=False)
    red = emb @ Vt[:k].T

    lookup = {n: red[i] for i, n in enumerate(names)}
    X = np.zeros((len(rbps), k), dtype=np.float32)
    for i, r in enumerate(rbps):
        if r in lookup:
            X[i] = lookup[r]
    return X, [f"esm_pc{i}" for i in range(k)]
