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


# --- L1+ : richer loop-anchored structure --------------------------------
DINUC = [a + b for a in BASES for b in BASES]
PLUS_STEM = 9   # offsets with enough support to be worth a column


def _helices(pairs: np.ndarray) -> list[tuple[int, int, int]]:
    """Contiguous stacked runs as (outer_i, outer_j, length)."""
    out, i = [], 0
    n = len(pairs)
    seen = set()
    while i < n:
        j = pairs[i]
        if j > i and i not in seen:
            length = 0
            a, b = i, j
            while a < b and pairs[a] == b:
                seen.add(a)
                length += 1
                a, b = a + 1, b - 1
            out.append((i, j, length))
        i += 1
    return out


def structural_features_plus(
    seqs: list[str], structures: list[str], mfes: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    """Second-order structural description, still in loop coordinates.

    L1 encodes each position independently. Binding, though, depends on local
    context in the fold -- a base pair sits next to another base pair, a bulge
    interrupts a stack at a particular depth. These are the features that encode
    that: dinucleotides at adjacent loop-anchored offsets, explicit bulge
    geometry, helix decomposition and arm asymmetry.
    """
    n = len(seqs)
    offsets = [o for o in range(-PLUS_STEM, PLUS_STEM) if o != 0]
    di_index = {o: i for i, o in enumerate(offsets)}
    dmap = {d: i for i, d in enumerate(DINUC)}

    X_di = np.zeros((n, len(offsets) * 16), dtype=np.float32)
    X_loopk = np.zeros((n, 4 + 16), dtype=np.float32)       # loop 1- and 2-mers
    X_paired = np.zeros((n, 2 * PLUS_STEM), dtype=np.float32)
    X_bulge = np.zeros((n, 2 * PLUS_STEM), dtype=np.float32)  # bulge by depth, per side
    scal = np.zeros((n, 10), dtype=np.float32)

    for r, (seq, st, mfe) in enumerate(zip(seqs, structures, mfes)):
        pairs = parse_pairs(st)
        ls, le = find_hairpin_loop(st)
        off = loop_offsets(st)
        L = len(seq)

        # dinucleotides at adjacent loop-anchored offsets
        for p in range(L - 1):
            o = off[p]
            if o in di_index and off[p + 1] == (o + 1 if o != -1 else 0):
                k = dmap.get(seq[p] + seq[p + 1])
                if k is not None:
                    X_di[r, di_index[o] * 16 + k] = 1.0

        # loop composition as k-mers, not just per-position one-hot
        if ls >= 0:
            loop = seq[ls : le + 1]
            for ch in loop:
                b = BASES.find(ch)
                if b >= 0:
                    X_loopk[r, b] += 1.0
            for i in range(len(loop) - 1):
                k = dmap.get(loop[i : i + 2])
                if k is not None:
                    X_loopk[r, 4 + k] += 1.0

            # paired / bulge state by depth, each arm separately
            for d in range(1, PLUS_STEM + 1):
                p5, p3 = ls - d, le + d
                if 0 <= p5 < L:
                    if pairs[p5] >= 0:
                        X_paired[r, d - 1] = 1.0
                    else:
                        X_bulge[r, d - 1] = 1.0
                if 0 <= p3 < L:
                    if pairs[p3] >= 0:
                        X_paired[r, PLUS_STEM + d - 1] = 1.0
                    else:
                        X_bulge[r, PLUS_STEM + d - 1] = 1.0

        hel = _helices(pairs)
        hel_lens = [h[2] for h in hel] if hel else [0]
        arm5 = ls if ls >= 0 else 0
        arm3 = (L - 1 - le) if le >= 0 else 0
        n_bulge5 = int(X_bulge[r, :PLUS_STEM].sum())
        n_bulge3 = int(X_bulge[r, PLUS_STEM:].sum())

        scal[r] = [
            len(hel),
            max(hel_lens),
            float(np.mean(hel_lens)),
            arm5,
            arm3,
            arm5 - arm3,                      # asymmetry
            n_bulge5,
            n_bulge3,
            n_bulge5 + n_bulge3,
            float(mfe) / max(len(hel), 1),    # energy per helix
        ]

    names = (
        [f"di{o:+d}_{d}" for o in offsets for d in DINUC]
        + [f"loopk_{b}" for b in BASES]
        + [f"loopk_{d}" for d in DINUC]
        + [f"paired5_d{d}" for d in range(1, PLUS_STEM + 1)]
        + [f"paired3_d{d}" for d in range(1, PLUS_STEM + 1)]
        + [f"bulge5_d{d}" for d in range(1, PLUS_STEM + 1)]
        + [f"bulge3_d{d}" for d in range(1, PLUS_STEM + 1)]
        + ["n_helix", "max_helix", "mean_helix", "arm5", "arm3", "arm_asym",
           "n_bulge5", "n_bulge3", "n_bulge_tot", "mfe_per_helix"]
    )
    X = np.hstack([X_di, X_loopk, X_paired, X_bulge, scal])
    return X, names


def wt_alignment_features(
    seqs: list[str], structures: list[str], rbp_table
) -> tuple[np.ndarray, list[str]]:
    """Mismatch profile against each wild-type site, aligned by the loop.

    Raw edit distance is a blunt scalar. Aligning a variant to a wild type by
    loop coordinate instead says *which* positions differ, which is what
    specificity actually turns on.

    CAUTION: S3 (the edit-distance shell split) is defined on distance to the
    wild types, so these features are circular there. Use on S1/S2 only.
    """
    refs = {}
    for _, row in rbp_table.iterrows():
        ref_seq = str(row["wt_binding_site_rna"])
        ref_st = str(row["wt_binding_site_structure"])
        refs[row["name"]] = (ref_seq, loop_offsets(ref_st))

    order = ["MS2", "PP7", "Qb"]
    span = list(range(-8, 9))
    per_ref = len(span) + 3
    X = np.zeros((len(seqs), per_ref * len(order)), dtype=np.float32)

    for r, (seq, st) in enumerate(zip(seqs, structures)):
        off = loop_offsets(st)
        by_off = {}
        for p, o in enumerate(off):
            by_off.setdefault(int(o), []).append(seq[p])

        for ri, name in enumerate(order):
            ref_seq, ref_off = refs[name]
            ref_by = {}
            for p, o in enumerate(ref_off):
                ref_by.setdefault(int(o), []).append(ref_seq[p])

            base = ri * per_ref
            n_mis = n_cmp = 0
            for k, o in enumerate(span):
                a, b = by_off.get(o), ref_by.get(o)
                if a is None or b is None:
                    X[r, base + k] = 0.5          # position absent in one of them
                    continue
                m = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
                worst = max(len(a), len(b))
                X[r, base + k] = m / max(worst, 1)
                n_mis += m
                n_cmp += worst
            X[r, base + len(span)] = n_mis
            X[r, base + len(span) + 1] = n_mis / max(n_cmp, 1)
            X[r, base + len(span) + 2] = len(by_off.get(0, [])) - len(ref_by.get(0, []))

    names = []
    for name in order:
        names += [f"wt{name}_off{o:+d}" for o in span]
        names += [f"wt{name}_mismatch", f"wt{name}_mismatch_frac", f"wt{name}_loopdiff"]
    return X, names
