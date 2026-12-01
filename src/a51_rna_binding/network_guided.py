"""ZHMolGraph-style network-guided features.

ZHMolGraph predicts RNA-protein interactions by running a GNN over the known
interaction network, with unsupervised language-model embeddings as node
features. Adapting it here needs one honest adjustment up front.

The interaction network in this dataset is bipartite with **three** protein
nodes. Worse, under any site-grouped split a test RNA has *no* edges in the
training graph at all, so bipartite message passing from its own neighbours
returns nothing. The network component as published cannot contribute here.

What can contribute is the other half of the idea: propagate labels along
RNA-RNA similarity, so an unmeasured site inherits from the measured sites it
resembles. That is a real network signal and it is testable. It also makes a
sharp prediction: on S2, where every test site is guaranteed to have no training
relative within 3 edits, propagation must collapse. If it does not, the split is
not doing what we claim.

Everything here is computed per fold from training labels only.
"""
from __future__ import annotations

import numpy as np

RADII = (1, 2, 3, 5)


def propagation_features(
    site_code: np.ndarray, rbp: np.ndarray, y: np.ndarray,
    train_idx: np.ndarray, dist: np.ndarray, proteins=("MS2", "PP7", "Qb"),
    radii=RADII, chunk: int = 1024,
) -> tuple[np.ndarray, list[str]]:
    """For each row, what did *similar* sites do with each protein in training?

    Returns, per protein and radius: the mean training label over sites within
    that radius, how many such sites there were, and -- for the row's own
    protein -- the same two values pulled out as direct features.
    """
    n_sites = dist.shape[0]
    n_rows = len(site_code)

    # per-protein training label vectors over the site index
    sums, counts = {}, {}
    for p in proteins:
        sel = train_idx[rbp[train_idx] == p]
        yv = np.zeros(n_sites, dtype=np.float32)
        cv = np.zeros(n_sites, dtype=np.float32)
        np.add.at(yv, site_code[sel], y[sel].astype(np.float32))
        np.add.at(cv, site_code[sel], 1.0)
        sums[p], counts[p] = yv, cv

    per_site_cols = len(proteins) * len(radii) * 2
    out = np.zeros((n_sites, per_site_cols), dtype=np.float32)

    for start in range(0, n_sites, chunk):
        stop = min(start + chunk, n_sites)
        block = dist[start:stop]
        col = 0
        for r in radii:
            W = (block <= r).astype(np.float32)
            # a site must never inform itself
            W[np.arange(stop - start), np.arange(start, stop)] = 0.0
            for p in proteins:
                cnt = W @ counts[p]
                tot = W @ sums[p]
                out[start:stop, col] = np.where(cnt > 0, tot / np.maximum(cnt, 1.0), 0.0)
                out[start:stop, col + 1] = cnt
                col += 2

    names = [f"prop_{p}_r{r}_{k}" for r in radii for p in proteins for k in ("mean", "n")]
    X = out[site_code]

    own = np.zeros((n_rows, len(radii) * 2), dtype=np.float32)
    for k, r in enumerate(radii):
        for pi, p in enumerate(proteins):
            base = (k * len(proteins) + pi) * 2
            rows = rbp == p
            own[rows, k * 2] = X[rows, base]
            own[rows, k * 2 + 1] = X[rows, base + 1]
    names += [f"prop_own_r{r}_{k}" for r in radii for k in ("mean", "n")]

    return np.hstack([X, own]).astype(np.float32), names
