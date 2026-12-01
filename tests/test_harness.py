"""Guards on the claims the benchmark makes.

These are not unit tests of convenience: each one checks a property the results
would be wrong without.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, noise_ceiling, LEAKY_COLUMNS, CLIP_LO
from a51_rna_binding import rungs as R
from a51_rna_binding.splits import (
    all_splits, split_lopo, split_lopo_strict, site_distance_matrix, greedy_cluster,
)
from a51_rna_binding.features import find_hairpin_loop, parse_pairs, loop_offsets


@pytest.fixture(scope="module")
def df():
    return load_interactions()


def test_noise_ceiling_reproduces_published_value(df):
    """Clipping at -20 must reproduce the r = 0.76 the paper reports.

    This is the anchor for every "% of ceiling" number we quote, so if the
    label transform drifts, the whole benchmark is miscalibrated.
    """
    c = noise_ceiling(df, clip=True)
    assert c.n_pairs == 55
    assert 0.74 <= c.pearson <= 0.78, c.pearson
    raw = noise_ceiling(df, clip=False)
    assert raw.pearson < c.pearson, "clipping should remove noise, not add it"


def test_label_is_clipped(df):
    assert df["y"].min() >= CLIP_LO
    assert df["y_raw"].min() < CLIP_LO, "raw label should still carry the tail"


def test_honest_splits_never_share_a_site(df):
    """The dataset's central trap: 97% of rows share their site with another row."""
    sites = df["site"].to_numpy()
    for name, split in all_splits(df).items():
        if not split.honest or name.startswith(("S4", "S5")):
            continue
        for train, test in split.folds:
            overlap = set(sites[train]) & set(sites[test])
            assert not overlap, f"{name} leaks {len(overlap)} sites"


def test_row_random_split_does_leak(df):
    """S0 is included precisely because it leaks; if it stopped, it would be
    measuring the wrong thing."""
    sites = df["site"].to_numpy()
    split = all_splits(df)["S0_row_random"]
    train, test = split.folds[0]
    assert set(sites[train]) & set(sites[test])
    assert split.honest is False


def test_lopo_holds_out_the_protein(df):
    rbp = df["rbp"].to_numpy()
    for split in (split_lopo(df), split_lopo_strict(df)):
        for name, (train, test) in zip(split.fold_names, split.folds):
            held = name.lstrip("->")
            assert held not in set(rbp[train]), f"{split.name} {name} leaks the protein"
            assert set(rbp[test]) == {held}


def test_strict_lopo_also_holds_out_the_site(df):
    sites = df["site"].to_numpy()
    for train, test in split_lopo_strict(df).folds:
        assert not (set(sites[train]) & set(sites[test]))


def test_cluster_split_test_sites_have_no_close_relative_in_train(df):
    """S2 claims 'no relative within 3 edits anywhere in training'. Verify it."""
    sites = df["site"].drop_duplicates().tolist()
    code = {s: i for i, s in enumerate(sites)}
    dist = site_distance_matrix(sites, cap=3)
    split = all_splits(df)["S2_cluster"]
    for train, test in split.folds:
        tr = np.unique(df["site"].to_numpy()[train])
        te = np.unique(df["site"].to_numpy()[test])
        if te.size == 0:
            continue
        block = dist[np.ix_([code[s] for s in te], [code[s] for s in tr])]
        assert block.min() > 3, "a test site has a close relative in training"


def test_no_leaky_column_reaches_the_feature_matrix(df):
    """design_class is prefixed ms2_/pp7_/qb_ and so encodes the answer."""
    _, names = R.build(df.head(200), "L1_structure")
    joined = " ".join(names).lower()
    for col in LEAKY_COLUMNS:
        assert col.lower() not in joined, f"{col} leaked into features"
    for token in ("design", "edit_dist", "rscore"):
        assert token not in joined


def test_onehot_protein_cannot_transfer(df):
    """The structural reason LOPO fails with a one-hot: the held-out protein's
    columns are identically zero in training."""
    sub = df.groupby("rbp", group_keys=False).head(800)
    X, _ = R.build(sub, "L0_sequence", protein_mode="onehot")
    train = (sub["rbp"] != "Qb").to_numpy()
    test = (sub["rbp"] == "Qb").to_numpy()
    assert test.sum() > 0 and train.sum() > 0
    active_in_test = np.abs(X[test]).sum(axis=0) > 0
    zero_in_train = np.abs(X[train]).sum(axis=0) == 0
    assert (active_in_test & zero_in_train).any()


def test_dot_bracket_parsing():
    st = "(((((.((....)))))))"
    pairs = parse_pairs(st)
    assert pairs[0] == 18 and pairs[18] == 0
    ls, le = find_hairpin_loop(st)
    assert (ls, le) == (8, 11)
    off = loop_offsets(st)
    assert off[8] == 0 and off[7] == -1 and off[12] == 1


def test_loop_anchoring_makes_lengths_comparable():
    """A 19-nt and a 25-nt hairpin should place their loop at the same coordinate."""
    a, b = "(((((.((....)))))))", "(((((.((((......)))))))))"
    oa, ob = loop_offsets(a), loop_offsets(b)
    assert (oa == 0).sum() == 4 and (ob == 0).sum() == 6
    assert oa[np.nonzero(oa == -1)[0][0]] == ob[np.nonzero(ob == -1)[0][0]]


def test_greedy_clustering_does_not_chain(df):
    """Single linkage collapses 83% of this library into one cluster."""
    sites = df["site"].drop_duplicates().tolist()
    labels = greedy_cluster(site_distance_matrix(sites, cap=3), 3)
    largest = np.bincount(labels).max() / len(sites)
    assert largest < 0.10, f"largest cluster is {largest:.1%} of sites"


def test_label_propagation_collapses_on_the_cluster_split(df):
    """S2 claims no test site has a training relative within 3 edits.

    Network-guided label propagation gives an independent check: if the claim
    holds, propagation at radius 1-3 must find *nothing* on S2, while finding
    plenty on S1. This is the property the whole S2 result rests on.
    """
    from a51_rna_binding.network_guided import propagation_features

    sites = df["site"].drop_duplicates().tolist()
    code = {s: i for i, s in enumerate(sites)}
    site_code = df["site"].map(code).to_numpy()
    dist = site_distance_matrix(sites, cap=5)
    splits = all_splits(df)

    def coverage(name):
        train, test = splits[name].folds[0]
        P, names = propagation_features(
            site_code, df["rbp"].to_numpy(), df["y"].to_numpy(), train, dist
        )
        cols = [i for i, n in enumerate(names)
                if n.startswith("prop_own") and n.endswith("_n")]
        return [float((P[test, c] > 0).mean()) for c in cols]  # radii 1,2,3,5

    s1 = coverage("S1_site")
    s2 = coverage("S2_cluster")

    assert s1[2] > 0.5, f"S1 should have close relatives, got {s1[2]:.2f}"
    for r, frac in zip((1, 2, 3), s2[:3]):
        assert frac == 0.0, f"S2 leaks a relative at radius {r}: {frac:.3f}"
