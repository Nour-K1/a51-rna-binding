"""Train/test splits, each answering a named generalisation question.

97% of rows share their RNA site with another row, because each site is measured
against up to three proteins.  A row-random split therefore puts the same site on
both sides and flatters the model badly.  Every honest split here groups by site.

S0  row-random        NOT honest. Reported only to quantify the inflation.
S1  site-level        fair in-distribution performance.
S2  sequence-cluster  hold out whole clusters of near-identical sites.
S3  edit-shell        train near the wild types, test far from them.
S4  leave-one-protein-out  train on two coat proteins, predict the third.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

Fold = tuple[np.ndarray, np.ndarray]


@dataclass
class Split:
    name: str
    question: str
    folds: list[Fold]
    honest: bool = True
    fold_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.fold_names:
            self.fold_names = [f"fold{i}" for i in range(len(self.folds))]

    def __len__(self) -> int:
        return len(self.folds)


# --- clustering -------------------------------------------------------------
def site_distance_matrix(sites: list[str], cap: int = 3, workers: int = -1) -> np.ndarray:
    """Pairwise Levenshtein distances between sites, capped at `cap`.

    Values above `cap` come back as `cap`+1, which is all we need: every use
    here is a "closer than cap?" test.  9,850 short strings -> ~97 MB as uint8.
    """
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein

    return process.cdist(
        sites, sites, scorer=Levenshtein.distance,
        score_cutoff=cap, workers=workers, dtype=np.uint8,
    )


def greedy_cluster(dist: np.ndarray, max_dist: int = 3) -> np.ndarray:
    """CD-HIT style greedy centroid clustering.

    Single linkage is unusable on this library: it is a dense mutational scan,
    so neighbours chain and 83% of sites collapse into one cluster at 3 edits.
    Greedy centroids instead give every cluster a bounded radius.
    """
    n = dist.shape[0]
    near = dist <= max_dist
    n_neighbours = near.sum(axis=1)
    labels = np.full(n, -1, dtype=np.int64)
    order = np.argsort(-n_neighbours)  # densest sequences become centroids first
    cid = 0
    for c in order.tolist():
        if labels[c] != -1:
            continue
        members = np.nonzero(near[c] & (labels == -1))[0]
        labels[members] = cid
        cid += 1
    return labels


def cluster_sites(sites: list[str], max_dist: int = 3, workers: int = -1) -> np.ndarray:
    return greedy_cluster(site_distance_matrix(sites, cap=max_dist, workers=workers), max_dist)


def prune_far_test(
    folds: list[Fold], site_code: np.ndarray, dist: np.ndarray, max_dist: int
) -> list[Fold]:
    """Drop test rows whose site has any training site within `max_dist` edits.

    Greedy clustering bounds cluster radius but does not stop two clusters
    touching at the boundary, so this enforces the property we actually want to
    claim: nothing in the test set has a close relative in training.
    """
    out = []
    for train, test in folds:
        train_sites = np.unique(site_code[train])
        test_sites = np.unique(site_code[test])
        # near[i] True if test_site i is within max_dist of ANY training site
        block = dist[np.ix_(test_sites, train_sites)]
        contaminated = test_sites[(block <= max_dist).any(axis=1)]
        keep = ~np.isin(site_code[test], contaminated)
        out.append((train, test[keep]))
    return out


def _group_kfold(groups: np.ndarray, n_folds: int, seed: int) -> list[Fold]:
    """K-fold over groups, assigning whole groups to folds (balanced by size)."""
    rng = np.random.default_rng(seed)
    uniq, counts = np.unique(groups, return_counts=True)
    order = rng.permutation(len(uniq))
    uniq, counts = uniq[order], counts[order]
    # greedy: put each group in the currently smallest fold
    loads = np.zeros(n_folds, dtype=int)
    assign: dict = {}
    for g, c in zip(uniq.tolist(), counts.tolist()):
        f = int(np.argmin(loads))
        assign[g] = f
        loads[f] += c
    fold_of_row = np.array([assign[g] for g in groups])
    idx = np.arange(len(groups))
    return [(idx[fold_of_row != f], idx[fold_of_row == f]) for f in range(n_folds)]


# --- split builders ---------------------------------------------------------
def split_row_random(df: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> Split:
    rng = np.random.default_rng(seed)
    fold_of_row = rng.integers(0, n_folds, len(df))
    idx = np.arange(len(df))
    folds = [(idx[fold_of_row != f], idx[fold_of_row == f]) for f in range(n_folds)]
    return Split(
        "S0_row_random",
        "none -- leaks sites across the split; reported only to show the inflation",
        folds,
        honest=False,
    )


def split_site(df: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> Split:
    folds = _group_kfold(df["site"].to_numpy(), n_folds, seed)
    return Split("S1_site", "a site we have never measured, against a known protein", folds)


def split_cluster(
    df: pd.DataFrame, n_folds: int = 5, seed: int = 0, max_dist: int = 3,
    dist: np.ndarray | None = None, sites: list[str] | None = None,
) -> Split:
    if sites is None:
        sites = df["site"].drop_duplicates().tolist()
    if dist is None:
        dist = site_distance_matrix(sites, cap=max_dist)
    labels = greedy_cluster(dist, max_dist)

    code_of_site = {s: i for i, s in enumerate(sites)}
    site_code = df["site"].map(code_of_site).to_numpy()
    groups = labels[site_code]

    folds = _group_kfold(groups, n_folds, seed)
    folds = prune_far_test(folds, site_code, dist, max_dist)
    return Split(
        "S2_cluster",
        f"a site with no relative within {max_dist} edits anywhere in training",
        folds,
    )


def split_edit_shell(df: pd.DataFrame, near: int = 6, far: int = 10) -> Split:
    """Train on sites close to some wild type, test on sites far from all of them.

    The shell is a *site-level* property (min distance to any of the three wild
    types), so the split never puts one site on both sides.  Sites in the buffer
    zone between `near` and `far` are discarded to keep the contrast sharp.
    """
    mind = df[["edit_dist_pp7", "edit_dist_ms2", "edit_dist_qb"]].min(axis=1).to_numpy()
    idx = np.arange(len(df))
    train = idx[mind <= near]
    test = idx[mind >= far]
    return Split(
        "S3_edit_shell",
        f"a site far from every wild type (>={far} edits), trained only on <={near}",
        [(train, test)],
        fold_names=[f"near<={near}_far>={far}"],
    )


def split_lopo(df: pd.DataFrame) -> Split:
    """Leave one coat protein out.  MS2 and Qb are homologous; PP7 is not."""
    rbp = df["rbp"].to_numpy()
    idx = np.arange(len(df))
    folds, names = [], []
    for held in ("MS2", "PP7", "Qb"):
        folds.append((idx[rbp != held], idx[rbp == held]))
        names.append(f"->{held}")
    return Split(
        "S4_lopo",
        "a coat protein never seen in training",
        folds,
        fold_names=names,
    )


def all_splits(df: pd.DataFrame, seed: int = 0, max_dist: int = 3) -> dict[str, Split]:
    sites = df["site"].drop_duplicates().tolist()
    dist = site_distance_matrix(sites, cap=max_dist)
    return {
        s.name: s
        for s in [
            split_row_random(df, seed=seed),
            split_site(df, seed=seed),
            split_cluster(df, seed=seed, max_dist=max_dist, dist=dist, sites=sites),
            split_edit_shell(df),
            split_lopo(df),
            split_lopo_strict(df, seed=seed),
        ]
    }


def split_lopo_strict(df: pd.DataFrame, n_folds: int = 3, seed: int = 0) -> Split:
    """Leave one protein out AND hold its sites out of training.

    Plain LOPO lets the model see the very same RNA site paired with the two
    training proteins, so only the protein is new.  That is the side quest as
    stated, but it is the easier half of the question.  Here both the protein
    and the site are unseen, which is the situation a new binder design is
    actually in.
    """
    rng = np.random.default_rng(seed)
    rbp = df["rbp"].to_numpy()
    sites = df["site"].to_numpy()
    idx = np.arange(len(df))

    folds, names = [], []
    for held in ("MS2", "PP7", "Qb"):
        test_mask = rbp == held
        held_sites = np.unique(sites[test_mask])
        keep_sites = rng.permutation(held_sites)[: len(held_sites) // 2]
        keep = np.isin(sites, keep_sites)
        train = idx[(~test_mask) & (~keep)]
        test = idx[test_mask & keep]
        folds.append((train, test))
        names.append(f"->{held}")
    return Split(
        "S5_lopo_strict",
        "an unseen protein AND an unseen site",
        folds,
        fold_names=names,
    )
