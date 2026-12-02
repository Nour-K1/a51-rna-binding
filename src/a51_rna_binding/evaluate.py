"""Metrics, bootstrap intervals and the ablation runner.

Every score is also reported as a fraction of the replicate noise ceiling
(r = 0.757), because a raw correlation means little without knowing how much of
the variance is measurable at all.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from .data import CLIP_LO, BINDER_THRESHOLD
from .splits import Split


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ar = pd.Series(np.asarray(a, dtype=float)).rank().to_numpy()
    br = pd.Series(np.asarray(b, dtype=float)).rank().to_numpy()
    return pearson(ar, br)


def auprc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Average precision.  Binders are only ~12% of rows, so AUPRC beats AUROC."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if labels.sum() == 0 or labels.sum() == labels.size:
        return float("nan")
    order = np.argsort(-scores)
    lab = labels[order]
    tp = np.cumsum(lab)
    precision = tp / np.arange(1, lab.size + 1)
    return float((precision * lab).sum() / lab.sum())


@dataclass
class Scores:
    pearson: float
    spearman: float
    auprc: float
    n: int
    pearson_lo: float = float("nan")
    pearson_hi: float = float("nan")
    degenerate: bool = False

    def frac_ceiling(self, ceiling: float) -> float:
        return self.pearson / ceiling

    def as_dict(self) -> dict:
        return asdict(self)


def score_predictions(
    y_clipped: np.ndarray, y_raw: np.ndarray, binder: np.ndarray,
    pred: np.ndarray, n_boot: int = 1000, seed: int = 0,
) -> Scores:
    # A constant prediction is not a failed metric but a real result: it is what
    # a protein one-hot must produce for a protein it never saw in training.
    degenerate = bool(np.std(pred) < 1e-9)
    p = pearson(y_clipped, pred)
    s = spearman(y_raw, pred)
    a = auprc(binder, pred)

    lo = hi = float("nan")
    if n_boot and len(pred) > 10:
        rng = np.random.default_rng(seed)
        n = len(pred)
        boots = np.empty(n_boot)
        for i in range(n_boot):
            idx = rng.integers(0, n, n)
            boots[i] = pearson(y_clipped[idx], pred[idx])
        boots = boots[np.isfinite(boots)]
        if boots.size:
            lo, hi = (float(v) for v in np.percentile(boots, [2.5, 97.5]))

    return Scores(p, s, a, int(len(pred)), lo, hi, degenerate)


def _call_fit(fit_predict, Xtr, ytr, Xte, groups):
    """Pass the grouping to models that accept one, without breaking those that
    do not. Only the boosted models carve an inner validation slice and so only
    they need it."""
    import inspect

    try:
        params = inspect.signature(fit_predict).parameters
    except (TypeError, ValueError):
        params = {}
    if "groups" in params:
        return fit_predict(Xtr, ytr, Xte, groups=groups)
    return fit_predict(Xtr, ytr, Xte)


def run_split(
    fit_predict, X: np.ndarray, df: pd.DataFrame, split: Split,
    pool: bool | None = None, n_boot: int = 1000,
) -> dict:
    """Run `fit_predict(X_train, y_train, X_test) -> pred` over a split.

    For K-fold splits the out-of-fold predictions are pooled and scored once,
    which is more stable than averaging per-fold correlations.  For LOPO each
    fold is a different protein, so folds are reported separately.
    """
    if pool is None:
        pool = len(split) > 1 and not split.name.startswith("S4")

    y = df["y"].to_numpy()
    y_raw = df["y_raw"].to_numpy()
    binder = df["binder"].to_numpy()

    site = df["site"].to_numpy() if "site" in df.columns else None

    per_fold, oof_pred, oof_idx = {}, [], []
    for fname, (tr, te) in zip(split.fold_names, split.folds):
        groups = site[tr] if site is not None else None
        pred = np.asarray(_call_fit(fit_predict, X[tr], y[tr], X[te], groups), dtype=float)
        oof_pred.append(pred)
        oof_idx.append(te)
        if not pool:
            per_fold[fname] = score_predictions(
                y[te], y_raw[te], binder[te], pred, n_boot=n_boot
            )

    if pool:
        idx = np.concatenate(oof_idx)
        pred = np.concatenate(oof_pred)
        overall = score_predictions(y[idx], y_raw[idx], binder[idx], pred, n_boot=n_boot)
    else:
        overall = None

    return {"split": split.name, "pooled": overall, "per_fold": per_fold, "honest": split.honest}


def results_table(rows: list[dict], ceiling: float) -> pd.DataFrame:
    """Flatten run_split outputs into one tidy table."""
    recs = []
    for r in rows:
        entries = []
        if r.get("pooled") is not None:
            entries.append(("", r["pooled"]))
        entries.extend(r.get("per_fold", {}).items())
        for fname, sc in entries:
            recs.append({
                "rung": r.get("rung", ""),
                "model": r.get("model", ""),
                "split": r["split"] + (f" {fname}" if fname else ""),
                "honest": r["honest"],
                "n": sc.n,
                "pearson": round(sc.pearson, 4),
                "ci95": f"[{sc.pearson_lo:.3f}, {sc.pearson_hi:.3f}]",
                "spearman": round(sc.spearman, 4),
                "auprc": round(sc.auprc, 4),
                "pct_ceiling": round(100 * sc.frac_ceiling(ceiling), 1),
                "degenerate": sc.degenerate,
            })
    return pd.DataFrame(recs)


# --- specificity: does the model distinguish the proteins at all? ------------
def specificity(
    site: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, min_proteins: int = 2
) -> float:
    """Spearman correlation after removing each RNA's mean response.

    A model that predicts the same value for all three proteins can still score a
    high overall correlation, because most of the variance in this assay is
    "is this RNA bindable at all" rather than "which protein binds it". Centring
    each site's measured and predicted values on that site's own mean removes the
    shared component and leaves only the protein-specific part.

    Only sites measured against at least `min_proteins` proteins can contribute:
    a site with one measurement has no within-site contrast to centre on.
    """
    df = pd.DataFrame({"site": site, "y": np.asarray(y_true, dtype=float),
                       "p": np.asarray(y_pred, dtype=float)})
    counts = df.groupby("site")["y"].transform("size")
    df = df[counts >= min_proteins]
    if len(df) < 3:
        return float("nan")
    df["yc"] = df["y"] - df.groupby("site")["y"].transform("mean")
    df["pc"] = df["p"] - df.groupby("site")["p"].transform("mean")
    return spearman(df["yc"].to_numpy(), df["pc"].to_numpy())


def recall_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> tuple[float, float, int]:
    """Recall@k, the random-selection baseline, and the number of positives.

    Precision@k is the wrong headline when positives are scarce: with 4 positives
    among 237 candidates it cannot exceed 4/50 = 0.08 at k = 50, so a perfect
    ranking still reports a small number. Recall@k has no such ceiling, and
    recall divided by k/n is exactly the enrichment over random selection.
    """
    labels = np.asarray(labels, dtype=int)
    n_pos = int(labels.sum())
    if n_pos == 0:
        return float("nan"), float("nan"), 0
    k = min(k, len(scores))
    top = np.argsort(-np.asarray(scores, dtype=float))[:k]
    return float(labels[top].sum() / n_pos), float(k / len(scores)), n_pos
