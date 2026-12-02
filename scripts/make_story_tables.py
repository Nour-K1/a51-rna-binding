"""Regenerate the result tables behind the narrative that had none.

Several claims in the write-up were computed in exploration and quoted from
notes rather than from a committed table, which makes them unreproducible and
unciteable. This script recomputes each one and writes it to results/tables, so
every number the README states has a file behind it.

  label_calibration.csv     which label treatment reproduces the published
                            replicate agreement of 0.76, and what harder
                            clipping does to it
  clustering.csv            single linkage against greedy centroids
  split_coverage.csv        the independent check that the splits hold out what
                            they claim: the fraction of test rows with a close
                            training relative
  cross_protein.csv         agreement between proteins on the same site, which
                            is what bounds how much a leaked row can tell you
  promiscuity.csv           how many sites bind more than one protein
  leakage_by_capacity.csv   row-random inflation against model capacity
  localisation.csv          where the structural gain sits: sites whose fold the
                            mutation disrupted, against sites whose fold it left
                            alone
  design_family_binders.csv strong-binder rate by design family
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import (  # noqa: E402
    CLIP_LO, BINDER_THRESHOLD, PROTEINS, load_interactions, load_proteins,
    noise_ceiling, replicate_pairs,
)
from a51_rna_binding.splits import (  # noqa: E402
    all_splits, greedy_cluster, site_distance_matrix,
)
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.models import lgbm_fit_predict, ridge_cv_fit_predict  # noqa: E402
from a51_rna_binding.evaluate import pearson  # noqa: E402

OUT = ROOT / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def _r(x, y):
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3:
        return float("nan")
    return float(np.corrcoef(x[keep], y[keep])[0, 1])


def _boot_ci(x, y, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, x.size, x.size)
        out[i] = _r(x[idx], y[idx])
    out = out[np.isfinite(out)]
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def label_calibration(df: pd.DataFrame) -> pd.DataFrame:
    """Replicate agreement under each candidate label treatment.

    Clipping harder always raises the ceiling, because squashing distinct values
    into one makes disagreeing replicates agree by construction. The treatment to
    choose is the one that reproduces the published 0.76, not the one that scores
    highest.
    """
    raw_x, raw_y = replicate_pairs(df, clip=False)
    rows = []

    def add(name, x, y, note):
        lo, hi = _boot_ci(x, y)
        rows.append({"treatment": name, "replicate_r": round(_r(x, y), 4),
                     "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                     "n_pairs": int(x.size),
                     "distinct_values_kept": int(np.unique(np.r_[x, y]).size),
                     "note": note})

    add("raw rscore", raw_x, raw_y, "heavy negative tail dominates Pearson")
    for lo in (-40.0, -20.0, -10.0, -5.0, -2.0):
        note = "chosen: reproduces the published 0.76" if lo == CLIP_LO else ""
        add(f"clip at {lo:.0f}", np.clip(raw_x, lo, None), np.clip(raw_y, lo, None), note)
    add("signed log1p", np.sign(raw_x) * np.log1p(np.abs(raw_x)),
        np.sign(raw_y) * np.log1p(np.abs(raw_y)), "compresses the tail smoothly")

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "label_calibration.csv", index=False)
    return out


def clustering(sites: list[str], dist: np.ndarray, max_dist: int = 3) -> pd.DataFrame:
    """Single linkage against greedy centroids, on the same distance matrix."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    near = csr_matrix(dist <= max_dist)
    n_single, lab_single = connected_components(near, directed=False)
    lab_greedy = greedy_cluster(dist, max_dist=max_dist)

    rows = []
    for name, lab, n in (("single linkage", lab_single, n_single),
                         ("greedy centroid (CD-HIT style)", lab_greedy,
                          int(lab_greedy.max()) + 1)):
        sizes = np.bincount(lab)
        rows.append({
            "method": name, "max_edit_distance": max_dist, "n_sites": len(sites),
            "n_clusters": int(n), "largest_cluster": int(sizes.max()),
            "largest_pct": round(100 * sizes.max() / len(sites), 1),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "clustering.csv", index=False)
    return out


def split_coverage(df, splits, site_code, dist, max_dist: int = 3) -> pd.DataFrame:
    """Fraction of test rows whose site has a close relative in training.

    This is the independent check on the splits. It uses a different tool from
    the one that built them -- a neighbour lookup, the thing label propagation
    needs -- so a split that only looked honest would fail here.
    """
    rows = []
    for name in ("S0_row_random", "S1_site", "S2_cluster", "S3_edit_shell"):
        if name not in splits:
            print(f"  (no split named {name}; skipping)", flush=True)
            continue
        split = splits[name]
        covered = total = 0
        for tr, te in split.folds:
            tr_sites = np.unique(site_code[tr])
            te_sites = np.unique(site_code[te])
            if te_sites.size == 0:
                continue
            block = dist[np.ix_(te_sites, tr_sites)]
            near_sites = set(te_sites[(block <= max_dist).any(axis=1)].tolist())
            covered += int(np.isin(site_code[te], list(near_sites)).sum())
            total += len(te)
        rows.append({"split": name, "question": split.question,
                     "n_test_rows": total,
                     "pct_with_close_train_relative": round(100 * covered / total, 1)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "split_coverage.csv", index=False)
    return out


def cross_protein(df: pd.DataFrame, ceiling: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How well one protein's response predicts another's, on the same site.

    This is the quantity that bounds leakage: a row-random split leaks a site's
    score under a different protein, which only helps to the extent these agree.
    """
    wide = df.pivot_table(index="site", columns="rbp", values="y", aggfunc="mean")
    rows = []
    for a, b in (("MS2", "PP7"), ("MS2", "Qb"), ("PP7", "Qb")):
        sub = wide[[a, b]].dropna()
        rows.append({"pair": f"{a}-{b}", "n_sites": len(sub),
                     "pearson": round(_r(sub[a].to_numpy(), sub[b].to_numpy()), 4)})
    rows.append({"pair": "same pair measured twice (replicate ceiling)",
                 "n_sites": int(noise_ceiling(df).n_pairs),
                 "pearson": round(ceiling, 4)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "cross_protein.csv", index=False)

    binders = df.pivot_table(index="site", columns="rbp", values="binder",
                             aggfunc="max")
    full = binders.dropna()
    counts = full.sum(axis=1).astype(int).value_counts().sort_index()
    prom = pd.DataFrame({
        "n_proteins_bound": counts.index,
        "n_sites": counts.to_numpy(),
        "pct_of_sites": (100 * counts / len(full)).round(1).to_numpy(),
    })
    prom["sites_measured_against_all_three"] = len(full)
    prom.to_csv(OUT / "promiscuity.csv", index=False)
    return out, prom


def leakage_by_capacity(df, splits, extra) -> pd.DataFrame:
    """Row-random inflation against model capacity, on one feature set.

    The brief warns that row-random splits flatter a model. How much they
    flatter it depends on whether the model can memorise an individual site,
    so the answer is a function of capacity rather than a single number.
    """
    from a51_rna_binding.evaluate import run_split

    X, _ = R.build(df, "L1_structure", extra, protein_mode="onehot")
    Xt, _ = R.build(df, "L1_structure", extra, protein_mode="columns")
    rows = []
    for name, fit, Xi in (("ridge regression", ridge_cv_fit_predict(), X),
                          ("gradient-boosted trees", lgbm_fit_predict(), Xt)):
        got = {}
        for sname in ("S0_row_random", "S1_site"):
            t = time.time()
            res = run_split(fit, Xi, df, splits[sname], n_boot=0)
            got[sname] = res["pooled"].pearson
            print(f"  {name} {sname}: r={got[sname]:.4f} [{time.time()-t:.0f}s]",
                  flush=True)
        rows.append({"model": name, "capacity": "low" if "ridge" in name else "medium",
                     "S0_row_random": round(got["S0_row_random"], 4),
                     "S1_site": round(got["S1_site"], 4),
                     "inflation": round(got["S0_row_random"] - got["S1_site"], 4)})

    # the deep nets were scored by their own scripts; read their tables
    for label, path, cap in (("1-D convolutional net", "cnn_structure.csv", "high"),
                             ("base-pair graph network", "gnn.csv", "high")):
        t = pd.read_csv(ROOT / "results/tables" / path).set_index("split").pearson
        rows.append({"model": label, "capacity": cap,
                     "S0_row_random": round(t["S0_row_random"], 4),
                     "S1_site": round(t["S1_site"], 4),
                     "inflation": round(t["S0_row_random"] - t["S1_site"], 4)})

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "leakage_by_capacity.csv", index=False)
    return out


def localisation(df, splits, extra) -> pd.DataFrame:
    """Where the structural gain sits.

    If the fold is doing physical work, the benefit of describing it should
    concentrate on sites whose mutation changed that fold, and vanish on sites
    whose fold still equals the wild type's -- there it is a constant, and a
    constant carries nothing the sequence does not already carry.
    """
    split = splits["S2_cluster"]
    site = df["site"].to_numpy()
    y = df["y"].to_numpy()
    fit = lgbm_fit_predict()

    preds, idx = {}, None
    for rung in ("L0_sequence", "L1_structure"):
        X, _ = R.build(df, rung, extra, protein_mode="columns")
        ps, ids = [], []
        for tr, te in split.folds:
            ps.append(np.asarray(fit(X[tr], y[tr], X[te], site[tr]), dtype=float))
            ids.append(te)
        preds[rung] = np.concatenate(ps)
        idx = np.concatenate(ids)
        print(f"  {rung}: pooled r={_r(y[idx], preds[rung]):.4f}", flush=True)

    # The library annotates pairing-preservation in design_class itself. Wild
    # types, controls and the literature sites carry no such annotation, so they
    # are excluded rather than swept into "preserved", which is what an earlier
    # pass did.
    cls = df["design_class"].fillna("")
    disrupted = cls.str.contains("_NOTpre").to_numpy()
    preserved = (cls.str.contains("_pre_") & ~cls.str.contains("_NOTpre")).to_numpy()
    n_unannotated = int((~disrupted & ~preserved)[idx].sum())
    print(f"  {n_unannotated} test rows carry no pairing annotation; excluded",
          flush=True)

    rows = []
    for name, mask in (("fold disrupted by the mutation", disrupted[idx]),
                       ("fold preserved (equals the wild type's)", preserved[idx])):
        l0 = _r(y[idx][mask], preds["L0_sequence"][mask])
        l1 = _r(y[idx][mask], preds["L1_structure"][mask])
        rows.append({"group": name, "n": int(mask.sum()),
                     "L0_sequence_only": round(l0, 4),
                     "L1_with_structure": round(l1, 4),
                     "gain": round(l1 - l0, 4)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "localisation.csv", index=False)
    return out


def design_family_binders(df: pd.DataFrame) -> pd.DataFrame:
    """Strong-binder rate by design family, against the protein it was designed for.

    The claim that the fold matters should be visible in the measurements before
    any model touches them.
    """
    # designed_for is lower case ("pp7") where rbp is not ("PP7"), so a direct
    # comparison matches nothing at all
    own = df[df["rbp"].str.lower() == df["designed_for"].str.lower()].copy()
    cls = own["design_class"].fillna("")

    def family(c: str) -> str:
        if "_pre_Stem_preGC" in c:
            return "stem changed, pairing preserved, GC preserved"
        if "_pre_Stem_notGC" in c:
            return "stem changed, pairing preserved, GC not preserved"
        if "loop" in c.lower():
            return "loop changed"
        if "_NOTpre_Stem" in c:
            return "stem changed, pairing NOT preserved"
        if "_NOTpre" in c:
            return "other, pairing NOT preserved"
        if "_pre_" in c:
            return "other, pairing preserved"
        return "wild type / control / literature"

    own["family"] = cls.map(family)
    g = own.groupby("family").agg(
        n=("binder", "size"), pct_strong=("binder", lambda s: round(100 * s.mean(), 1)))
    out = g.reset_index().sort_values("pct_strong", ascending=False)
    out["binder_threshold"] = BINDER_THRESHOLD
    out.to_csv(OUT / "design_family_binders.csv", index=False)
    return out


def main() -> None:
    df = load_interactions()
    ceil = noise_ceiling(df)
    print(f"{ceil}\n", flush=True)
    extra = {"rbp_table": load_proteins()}
    splits = all_splits(df)

    sites = df.drop_duplicates("site")["aptamer_rna"].tolist()
    site_order = df.drop_duplicates("site")["site"].tolist()
    code = {s: i for i, s in enumerate(site_order)}
    site_code = df["site"].map(code).to_numpy()
    print("building the site distance matrix", flush=True)
    dist = site_distance_matrix(sites, cap=3)

    print("\nlabel calibration")
    print(label_calibration(df).to_string(index=False))
    print("\nclustering")
    print(clustering(sites, dist).to_string(index=False))
    print("\nsplit coverage")
    print(split_coverage(df, splits, site_code, dist).to_string(index=False))
    print("\ncross-protein agreement")
    cp, prom = cross_protein(df, ceil.pearson)
    print(cp.to_string(index=False))
    print(prom.to_string(index=False))
    print("\ndesign families")
    print(design_family_binders(df).to_string(index=False))
    print("\nleakage by capacity", flush=True)
    print(leakage_by_capacity(df, splits, extra).to_string(index=False))
    print("\nlocalisation", flush=True)
    print(localisation(df, splits, extra).to_string(index=False))


if __name__ == "__main__":
    main()
