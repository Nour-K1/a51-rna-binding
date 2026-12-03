"""Models.

Closed-form ridge is the common denominator across every rung of the ablation:
deterministic, no tuning noise, so a difference between two rows is a difference
in the information supplied rather than in optimiser luck.  Gradient boosting is
run on top of the better rungs only.
"""
from __future__ import annotations

import numpy as np


class Ridge:
    """Ridge regression via SVD, with standardisation and an intercept.

    Solved through the Gram matrix so that re-solving for another alpha is
    nearly free, which is what makes the built-in alpha search cheap.
    """

    def __init__(self, alpha: float = 10.0, standardize: bool = True):
        self.alpha = alpha
        self.standardize = standardize

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Ridge":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu_ = X.mean(axis=0)
        if self.standardize:
            self.sd_ = X.std(axis=0)
            self.sd_[self.sd_ < 1e-8] = 1.0
        else:
            self.sd_ = np.ones(X.shape[1])
        Xc = (X - self.mu_) / self.sd_
        self.y_mean_ = y.mean()
        yc = y - self.y_mean_

        # Eigendecomposition of the Gram matrix: O(n p^2) for the product plus
        # O(p^3) for the decomposition, versus a full SVD of X.  Re-solving for
        # another alpha is then just a rescale of the eigenvalues.
        G = Xc.T @ Xc
        b = Xc.T @ yc
        evals, V = np.linalg.eigh(G)
        evals = np.clip(evals, 0.0, None)
        self._evals, self._V, self._Vtb = evals, V, V.T @ b
        self._set_alpha(self.alpha)
        return self

    def _set_alpha(self, alpha: float) -> None:
        self.alpha = alpha
        self.coef_ = self._V @ (self._Vtb / (self._evals + alpha))

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return ((X - self.mu_) / self.sd_) @ self.coef_ + self.y_mean_


def ridge_fit_predict(alpha: float = 10.0):
    def f(Xtr, ytr, Xte):
        return Ridge(alpha=alpha).fit(Xtr, ytr).predict(Xte)
    return f


def ridge_cv_fit_predict(alphas=(1, 10, 100, 1000, 10000), val_frac: float = 0.2, seed: int = 0):
    """Ridge with alpha chosen on a random inner validation slice of the training rows.

    Note: the inner slice is row-random, so it is only used to pick a
    regularisation strength, never to report a score.
    """
    def f(Xtr, ytr, Xte):
        rng = np.random.default_rng(seed)
        n = len(Xtr)
        perm = rng.permutation(n)
        n_val = max(50, int(n * val_frac))
        val, sub = perm[:n_val], perm[n_val:]
        m = Ridge().fit(Xtr[sub], ytr[sub])
        best, best_r = None, -np.inf
        for a in alphas:
            m._set_alpha(a)
            p = m.predict(Xtr[val])
            if np.std(p) < 1e-12:
                continue
            r = np.corrcoef(p, ytr[val])[0, 1]
            if np.isfinite(r) and r > best_r:
                best_r, best = r, a
        return Ridge(alpha=best if best is not None else 10.0).fit(Xtr, ytr).predict(Xte)
    return f


def gbm_fit_predict(max_iter: int = 400, learning_rate: float = 0.06,
                    max_leaf_nodes: int = 31, seed: int = 0):
    """sklearn HistGradientBoosting.

    Originally used instead of LightGBM, whose macOS wheel needs a libomp that
    was not installed at the time. That is fixed (scripts/fix_lightgbm_openmp.sh)
    and every committed table now comes from LightGBM, so nothing here depends on
    this path; it is kept only for `run_ablation.py --models gbm`, as a check that
    a result is not an artefact of one booster.

    Early stopping below is deliberately slow. sklearn will not accept a
    validation set you supply, so the grouped slice has to be enforced by growing
    the model in increments, which costs roughly an order of magnitude more than
    LightGBM's native eval set. Correct and unused beats fast and leaky.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    def f(Xtr, ytr, Xte, groups=None, step: int = 25, n_iter_no_change: int = 50):
        """Early stopping against a grouped validation slice.

        sklearn's own early stopping carves `validation_fraction` at random from
        the rows, and will not take a validation set you supply. On this assay
        that leaks: a site appears with up to three proteins, so a row-random
        slice puts the same site in both halves and early stopping fires against
        rows the model has effectively seen.

        So the slice is carved here, grouped like the outer split, and the model
        is grown in `step`-tree increments with warm_start until the held-out
        error stops improving. The winning iteration count is then refit from
        scratch, because warm_start cannot roll trees back.
        """
        val, sub = _inner_split(len(Xtr), groups, seed)
        Xs, ys, Xv, yv = Xtr[sub], ytr[sub], Xtr[val], ytr[val]

        common = dict(learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
                      random_state=seed, early_stopping=False)
        m = HistGradientBoostingRegressor(max_iter=step, warm_start=True, **common)

        best_err, best_iter, since = float("inf"), step, 0
        for it in range(step, max_iter + 1, step):
            m.set_params(max_iter=it)
            m.fit(Xs, ys)
            err = float(np.mean((m.predict(Xv) - yv) ** 2))
            if err < best_err - 1e-12:
                best_err, best_iter, since = err, it, 0
            else:
                since += step
                if since >= n_iter_no_change:
                    break

        final = HistGradientBoostingRegressor(max_iter=best_iter, **common)
        final.fit(Xs, ys)
        return final.predict(Xte)
    return f


def mean_fit_predict():
    def f(Xtr, ytr, Xte):
        return np.full(len(Xte), ytr.mean())
    return f


def _inner_split(n: int, groups=None, seed: int = 0):
    """Validation slice for early stopping, grouped when a grouping is supplied.

    A row-random inner slice leaks RNA sites between the fitting and validation
    halves, because the same site appears with up to three proteins. That
    overstates inner validation performance and biases where early stopping
    fires. Grouping the inner slice the same way the outer split is grouped
    removes it.
    """
    rng = np.random.default_rng(seed)
    n_val = max(200, int(0.15 * n))
    if groups is None:
        perm = rng.permutation(n)
        return perm[:n_val], perm[n_val:]
    groups = np.asarray(groups)
    uniq = rng.permutation(np.unique(groups))
    val_mask = np.zeros(n, dtype=bool)
    taken = 0
    chosen = set()
    for g in uniq:
        if taken >= n_val:
            break
        chosen.add(g)
        taken += int((groups == g).sum())
    val_mask = np.isin(groups, list(chosen))
    idx = np.arange(n)
    if val_mask.sum() == 0 or val_mask.all():
        perm = rng.permutation(n)
        return perm[:n_val], perm[n_val:]
    return idx[val_mask], idx[~val_mask]


def lgbm_fit_predict(
    n_estimators: int = 600, learning_rate: float = 0.05, num_leaves: int = 31,
    min_child_samples: int = 20, subsample: float = 0.9, colsample_bytree: float = 0.8,
    seed: int = 0, n_jobs: int = -1,
):
    """LightGBM with an early-stopping slice carved from the training rows.

    Kept alongside the sklearn booster rather than replacing it: every number
    already reported was produced by HistGradientBoosting, so the two are
    compared explicitly before any result is restated.
    """
    import lightgbm as lgb

    def f(Xtr, ytr, Xte, groups=None):
        val, sub = _inner_split(len(Xtr), groups, seed)
        m = lgb.LGBMRegressor(
            n_estimators=n_estimators, learning_rate=learning_rate,
            num_leaves=num_leaves, min_child_samples=min_child_samples,
            subsample=subsample, subsample_freq=1, colsample_bytree=colsample_bytree,
            random_state=seed, n_jobs=n_jobs, verbose=-1,
        )
        m.fit(
            Xtr[sub], ytr[sub],
            eval_set=[(Xtr[val], ytr[val])],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )
        return m.predict(Xte)

    return f


def lgbm_classifier_fit_predict(
    n_estimators: int = 600, learning_rate: float = 0.05, num_leaves: int = 31,
    seed: int = 0, n_jobs: int = -1, threshold: float = 3.5,
):
    """Predict P(strong binder) directly instead of regressing rscore.

    The regressor compresses the dynamic range by about 52%: it orders families
    correctly but pulls the extremes toward the mean, which is precisely the
    behaviour that costs it on the one question a bench scientist asks -- will
    this site bind. A classifier is not asked to reproduce the magnitude, only to
    separate the 12% that bind, so compression cannot hurt it the same way.

    `threshold` is applied to the RAW rscore, matching the dataset's own
    definition of a strong binder.
    """
    import lightgbm as lgb

    def f(Xtr, ytr, Xte, groups=None):
        labels = (np.asarray(ytr) > threshold).astype(int)
        if labels.sum() < 10 or labels.sum() == len(labels):
            return np.full(len(Xte), float(labels.mean()))
        val, sub = _inner_split(len(Xtr), groups, seed)
        if labels[sub].sum() < 5:
            val, sub = _inner_split(len(Xtr), None, seed)
        m = lgb.LGBMClassifier(
            n_estimators=n_estimators, learning_rate=learning_rate,
            num_leaves=num_leaves, random_state=seed, n_jobs=n_jobs, verbose=-1,
        )
        m.fit(Xtr[sub], labels[sub], eval_set=[(Xtr[val], labels[val])],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
        return m.predict_proba(Xte)[:, 1]

    return f
