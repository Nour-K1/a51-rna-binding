"""Feature construction: L0 sequence, L1 loop-anchored structure.

The central idea in L1 is the *loop-anchored* coordinate.  These sites are
hairpins of 14-27 nt, and the positions that decide binding sit far apart in
sequence but adjacent in the fold.  Indexing from the 5' end makes a 19-nt and a
25-nt site incomparable; indexing from the hairpin loop outwards makes them the
same kind of object, and puts each base pair at a stable coordinate.
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

BASES = "ACGU"
PAIR_TYPES = ("AU", "UA", "GC", "CG", "GU", "UG")
MAX_STEM = 12
MAX_LOOP = 12


# --- dot-bracket parsing ----------------------------------------------------
def parse_pairs(structure: str) -> np.ndarray:
    """Pair table: pairs[i] = partner index, or -1 if unpaired."""
    pairs = np.full(len(structure), -1, dtype=np.int64)
    stack: list[int] = []
    for i, ch in enumerate(structure):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            if stack:
                j = stack.pop()
                pairs[i] = j
                pairs[j] = i
    return pairs


def find_hairpin_loop(structure: str) -> tuple[int, int]:
    """Return (start, end) inclusive of the hairpin loop.

    The hairpin loop is the unpaired run enclosed by a pair with nothing paired
    inside it.  If a structure has several (multiloops), the widest is taken.
    Returns (-1, -1) for a structure with no closed loop at all.
    """
    pairs = parse_pairs(structure)
    best = (-1, -1)
    best_width = -1
    for j in range(len(structure)):
        i = pairs[j]
        if i == -1 or i >= j:
            continue
        # (i, j) is a pair; is everything strictly inside unpaired?
        inner = pairs[i + 1 : j]
        if inner.size and np.all(inner == -1):
            width = j - i - 1
            if width > best_width:
                best_width = width
                best = (i + 1, j - 1)
    return best


def loop_offsets(structure: str) -> np.ndarray:
    """Per-position coordinate relative to the hairpin loop.

    0 marks loop interior; negative values count outwards along the 5' stem
    (-1 adjacent to the loop); positive values count outwards along the 3' stem.
    """
    n = len(structure)
    ls, le = find_hairpin_loop(structure)
    off = np.zeros(n, dtype=np.int64)
    if ls < 0:
        return off
    for p in range(n):
        if p < ls:
            off[p] = p - ls
        elif p > le:
            off[p] = p - le
        else:
            off[p] = 0
    return off


# --- L0: sequence only ------------------------------------------------------
def _kmer_vocab(ks) -> list[str]:
    vocab = []
    for k in ks:
        vocab.extend("".join(p) for p in product(BASES, repeat=k))
    return vocab


def kmer_features(seqs: list[str], ks=(1, 2, 3, 4)) -> tuple[np.ndarray, list[str]]:
    vocab = _kmer_vocab(ks)
    index = {kmer: i for i, kmer in enumerate(vocab)}
    X = np.zeros((len(seqs), len(vocab)), dtype=np.float32)
    for r, s in enumerate(seqs):
        for k in ks:
            for i in range(len(s) - k + 1):
                j = index.get(s[i : i + k])
                if j is not None:
                    X[r, j] += 1.0
    return X, [f"kmer_{v}" for v in vocab]


def positional_onehot(seqs: list[str], width: int = 27) -> tuple[np.ndarray, list[str]]:
    """Naive 5'-anchored one-hot, zero padded.  Deliberately length-naive: this
    is the encoding L1 is meant to improve on."""
    X = np.zeros((len(seqs), width * 4), dtype=np.float32)
    for r, s in enumerate(seqs):
        for p, ch in enumerate(s[:width]):
            b = BASES.find(ch)
            if b >= 0:
                X[r, p * 4 + b] = 1.0
    names = [f"pos{p}_{b}" for p in range(width) for b in BASES]
    return X, names


# --- L1: loop-anchored structural features ---------------------------------
def structural_features(
    seqs: list[str], structures: list[str], mfes: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    """Loop-anchored one-hot, pair identity by distance from the loop, and
    scalar hairpin geometry."""
    n = len(seqs)

    stem_cols = [o for o in range(-MAX_STEM, MAX_STEM + 1) if o != 0]
    stem_index = {o: i for i, o in enumerate(stem_cols)}
    X_stem = np.zeros((n, len(stem_cols) * 4), dtype=np.float32)
    X_loop = np.zeros((n, MAX_LOOP * 4), dtype=np.float32)
    # pair identity at each 5'-side distance from the loop
    X_pair = np.zeros((n, MAX_STEM * (len(PAIR_TYPES) + 1)), dtype=np.float32)
    scalars = np.zeros((n, 12), dtype=np.float32)

    for r, (seq, st, mfe) in enumerate(zip(seqs, structures, mfes)):
        pairs = parse_pairs(st)
        ls, le = find_hairpin_loop(st)
        off = loop_offsets(st)
        L = len(seq)

        for p, ch in enumerate(seq):
            b = BASES.find(ch)
            if b < 0:
                continue
            o = off[p]
            if o == 0:
                k = p - ls if ls >= 0 else 0
                if 0 <= k < MAX_LOOP:
                    X_loop[r, k * 4 + b] = 1.0
            elif o in stem_index:
                X_stem[r, stem_index[o] * 4 + b] = 1.0

        # base-pair identity by distance d from the loop on the 5' side
        if ls >= 0:
            for d in range(1, MAX_STEM + 1):
                p = ls - d
                if p < 0:
                    break
                q = pairs[p]
                base = (d - 1) * (len(PAIR_TYPES) + 1)
                if q == -1:
                    X_pair[r, base + len(PAIR_TYPES)] = 1.0  # unpaired (bulge)
                else:
                    pt = seq[p] + seq[q]
                    if pt in PAIR_TYPES:
                        X_pair[r, base + PAIR_TYPES.index(pt)] = 1.0

        loop_seq = seq[ls : le + 1] if ls >= 0 else ""
        n_paired = int((pairs >= 0).sum())
        stem_region = np.arange(L)[(off != 0)]
        n_bulge = int((pairs[stem_region] == -1).sum()) if stem_region.size else 0
        gc = sum(ch in "GC" for ch in seq)

        scalars[r] = [
            L,
            float(mfe),
            float(mfe) / max(L, 1),
            len(loop_seq),
            n_paired / 2,
            n_bulge,
            gc / max(L, 1),
            loop_seq.count("A"),
            loop_seq.count("C"),
            loop_seq.count("G"),
            loop_seq.count("U"),
            float(ls >= 0),
        ]

    names = (
        [f"stem{o:+d}_{b}" for o in stem_cols for b in BASES]
        + [f"loop{k}_{b}" for k in range(MAX_LOOP) for b in BASES]
        + [f"pair_d{d}_{t}" for d in range(1, MAX_STEM + 1) for t in (*PAIR_TYPES, "none")]
        + ["len", "mfe", "mfe_per_nt", "loop_len", "n_pairs", "n_bulge", "gc_frac",
           "loop_A", "loop_C", "loop_G", "loop_U", "has_loop"]
    )
    X = np.hstack([X_stem, X_loop, X_pair, scalars])
    return X, names


# --- protein side -----------------------------------------------------------
def protein_onehot(rbps: list[str]) -> tuple[np.ndarray, list[str]]:
    cats = ["MS2", "PP7", "Qb"]
    X = np.zeros((len(rbps), len(cats)), dtype=np.float32)
    for r, p in enumerate(rbps):
        if p in cats:
            X[r, cats.index(p)] = 1.0
    return X, [f"rbp_{c}" for c in cats]


def interact(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Row-wise outer product, so the model can give each protein its own
    weights on every RNA feature while still sharing one fit."""
    return (X[:, :, None] * P[:, None, :]).reshape(len(X), -1)


# --- protein descriptors (L4) ----------------------------------------------
AAS = "ACDEFGHIKLMNPQRSTVWY"
# Kyte-Doolittle hydropathy
KD = {"A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2,
      "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5,
      "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3}


def protein_descriptors(rbps: list[str], rbp_table) -> tuple[np.ndarray, list[str]]:
    """Composition-based descriptor for each coat protein.

    With only three proteins in the dataset this cannot be a rich learned
    representation -- it is a three-point lookup in a continuous space.  Its one
    real advantage over a one-hot is that an unseen protein still lands
    *somewhere*, so leave-one-protein-out produces an interpolation rather than
    an undefined column.  Whether that interpolation is any good is exactly what
    the LOPO experiment measures.
    """
    seq_of = dict(zip(rbp_table["name"], rbp_table["aa_seq"]))
    cache: dict[str, np.ndarray] = {}
    for name, seq in seq_of.items():
        seq = str(seq)
        L = max(len(seq), 1)
        comp = np.array([seq.count(a) / L for a in AAS], dtype=np.float32)
        charge = (seq.count("K") + seq.count("R") - seq.count("D") - seq.count("E")) / L
        hydro = float(np.mean([KD.get(c, 0.0) for c in seq])) if seq else 0.0
        arom = sum(seq.count(a) for a in "FWY") / L
        cache[name] = np.concatenate([comp, [L / 100.0, charge, hydro, arom]]).astype(np.float32)

    dim = len(AAS) + 4
    X = np.zeros((len(rbps), dim), dtype=np.float32)
    for i, r in enumerate(rbps):
        if r in cache:
            X[i] = cache[r]
    names = [f"prot_{a}" for a in AAS] + ["prot_len", "prot_charge", "prot_hydro", "prot_arom"]
    return X, names
