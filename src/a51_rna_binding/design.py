"""Designing orthogonal binding sites.

The brief asks for sites that bind one coat protein and not the other two, that
share little sequence with each other, and that fold as intended -- argued from
held-out evidence, since nothing can be measured in two days.

The argument has to be made in the right order.  Proposing sequences is easy;
the hard part is establishing that the model's *orthogonality calls* are
trustworthy, which is a question that can be answered on held-out data before a
single new sequence is proposed.  `orthogonality_precision` does that, and it is
the number the design claim rests on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PROTEINS = ("MS2", "PP7", "Qb")


def orthogonality_precision(
    pred_wide: pd.DataFrame, true_wide: pd.DataFrame,
    target: str, bind_thr: float = 3.5, off_thr: float = 1.0, top_k: int = 50,
) -> dict:
    """Of the held-out sites the model ranks as orthogonal for `target`, how many are?

    "Truly orthogonal" means measured rscore above `bind_thr` on the target and
    below `off_thr` on both others.  This is a precision-at-k, which is the
    quantity a designer actually cares about: they will synthesise the top few,
    not the whole ranking.
    """
    others = [p for p in PROTEINS if p != target]
    common = pred_wide.index.intersection(true_wide.dropna(subset=list(PROTEINS)).index)
    if len(common) == 0:
        return {"target": target, "n": 0, "precision": float("nan"), "base_rate": float("nan")}

    pw = pred_wide.loc[common]
    tw = true_wide.loc[common]

    score = pw[target] - pw[others].max(axis=1)
    truly = (tw[target] > bind_thr) & (tw[others] < off_thr).all(axis=1)

    k = min(top_k, len(common))
    top = score.sort_values(ascending=False).head(k).index
    return {
        "target": target,
        "n": int(len(common)),
        "top_k": k,
        "precision": float(truly.loc[top].mean()),
        "base_rate": float(truly.mean()),
        "enrichment": float(truly.loc[top].mean() / truly.mean()) if truly.mean() > 0 else float("nan"),
        "n_truly_orthogonal": int(truly.sum()),
    }


def inverse_fold_candidates(
    target_structure: str, n: int = 200, seed: int = 0, max_tries: int = 6,
) -> list[str]:
    """Sample novel sequences that fold into `target_structure`.

    Uses ViennaRNA inverse folding, then keeps only sequences whose MFE fold
    actually matches the target, so "folds the way you intend" is enforced
    rather than hoped for.
    """
    import RNA

    rng = np.random.default_rng(seed)
    L = len(target_structure)
    out: list[str] = []
    seen: set[str] = set()

    for _ in range(n * max_tries):
        if len(out) >= n:
            break
        start = "".join(rng.choice(list("ACGU"), size=L))
        seq, _ = RNA.inverse_fold(start, target_structure)
        seq = seq.upper().replace("T", "U")
        if seq in seen:
            continue
        seen.add(seq)
        fold, _ = RNA.fold(seq)
        if fold == target_structure:
            out.append(seq)
    return out


def greedy_diverse(seqs: list[str], scores: np.ndarray, k: int, min_dist: int = 8) -> list[int]:
    """Pick k high-scoring sequences that are mutually at least `min_dist` edits apart.

    Cassettes fail when they repeat sequence -- that is the whole reason this
    dataset exists -- so diversity is a hard constraint, not a tiebreak.
    """
    from rapidfuzz.distance import Levenshtein

    order = np.argsort(-scores)
    chosen: list[int] = []
    for i in order.tolist():
        if all(Levenshtein.distance(seqs[i], seqs[j]) >= min_dist for j in chosen):
            chosen.append(i)
        if len(chosen) >= k:
            break
    return chosen


# --- motif-seeded generation with model-in-the-loop search ------------------
def motif_positions(structure: str) -> tuple[list[int], list[int]]:
    """Split positions into the recognition motif and the randomisable stems.

    Our own attribution and the design families agree on where recognition
    lives: altering the stem while preserving pairing leaves 36.7% of variants
    binding, against 7.0% when the loop is altered. So the loop and any bulged
    position are the motif, and the paired stem positions are free.
    """
    from .features import parse_pairs, find_hairpin_loop

    pairs = parse_pairs(structure)
    ls, le = find_hairpin_loop(structure)
    motif, free = [], []
    for p in range(len(structure)):
        in_loop = ls >= 0 and ls <= p <= le
        bulged = pairs[p] < 0 and not in_loop
        (motif if (in_loop or bulged) else free).append(p)
    return motif, free


def seed_from_wildtype(wt_seq: str, wt_struct: str, rng) -> str:
    """Keep the motif of a wild-type site, randomise its stems with valid pairs."""
    from .features import parse_pairs

    pairs = parse_pairs(wt_struct)
    motif, _ = motif_positions(wt_struct)
    motif_set = set(motif)
    seq = list(wt_seq)
    complements = [("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")]
    for p in range(len(seq)):
        q = pairs[p]
        if p in motif_set or q < 0 or q < p:
            continue
        a, b = complements[rng.integers(len(complements))]
        seq[p], seq[q] = a, b
    return "".join(seq)


def hill_climb(
    seq: str, target_struct: str, score_fn, rng, steps: int = 120,
    keep_motif: bool = True, restarts_on_stall: int = 30,
):
    """Mutate stem pairs, keep changes that raise the score and keep the fold.

    Blind generation then filtering wastes nearly everything: only 1 of 1500
    inverse-folded candidates is predicted to prefer MS2. Putting the model in
    the loop searches the same space directed instead of by rejection. Base pairs
    are mutated as pairs so the intended structure survives by construction, and
    the fold is re-checked because a compensatory swap can still refold.
    """
    import RNA

    from .features import parse_pairs

    pairs = parse_pairs(target_struct)
    _, free = motif_positions(target_struct)
    free_pairs = sorted({(min(p, pairs[p]), max(p, pairs[p]))
                         for p in free if pairs[p] >= 0})
    if not free_pairs:
        return seq, score_fn([seq])[0]

    complements = [("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")]
    best = list(seq)
    best_score = score_fn(["".join(best)])[0]
    stall = 0

    for _ in range(steps):
        cand = list(best)
        n_mut = 1 + int(rng.integers(0, 2))
        for _ in range(n_mut):
            i, j = free_pairs[rng.integers(len(free_pairs))]
            a, b = complements[rng.integers(len(complements))]
            cand[i], cand[j] = a, b
        cs = "".join(cand)
        if RNA.fold(cs)[0] != target_struct:
            stall += 1
        else:
            sc = score_fn([cs])[0]
            if sc > best_score:
                best, best_score, stall = cand, sc, 0
            else:
                stall += 1
        if stall >= restarts_on_stall:
            break
    return "".join(best), best_score


def motif_inverse_fold(
    wt_seq: str, wt_struct: str, rng, tries: int = 12,
) -> str | None:
    """Randomise the stems, then repair the fold while holding the motif fixed.

    Replacing stem pairs with other valid pairs keeps the structure *possible*
    but not necessarily the minimum-free-energy one -- ViennaRNA often finds a
    different fold for the new sequence. So each seed is passed through inverse
    folding to repair it, the motif is then restored (inverse folding is free to
    change it), and the fold is re-checked. Returns None if no attempt yields a
    sequence that both folds correctly and keeps the motif.
    """
    import RNA

    motif, _ = motif_positions(wt_struct)
    motif_chars = {p: wt_seq[p] for p in motif}

    for _ in range(tries):
        seed = seed_from_wildtype(wt_seq, wt_struct, rng)
        repaired, _ = RNA.inverse_fold(seed, wt_struct)
        cand = list(repaired.upper().replace("T", "U"))
        for p, ch in motif_chars.items():
            cand[p] = ch
        cs = "".join(cand)
        if RNA.fold(cs)[0] == wt_struct:
            return cs
    return None
