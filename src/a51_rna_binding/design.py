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
