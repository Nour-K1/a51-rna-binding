"""Motif-seeded design with the model in the search loop, plus a stability check.

Blind inverse folding optimises the structure and ignores the sequence, so only
1 of 1500 candidates was predicted to prefer MS2. Two changes, both taken from
our own measurements:

1. Seed from the recognition motif. Altering a stem while preserving pairing
   leaves 36.7% of measured variants binding; altering the loop leaves 7.0%. So
   the loop and bulged positions are held at the wild-type identity and the stems
   are randomised, then the fold is repaired by inverse folding. This is also
   what the cassette application needs: sites that share the recognition element
   and differ everywhere else.

2. Put the model in the loop. Instead of generating blind and rejecting, mutate
   stem pairs and keep changes that raise the orthogonality score while the fold
   still matches.

Two controls, because searching against a model's score inflates that score.

  Searcher / judge split. The sites are split in half by RNA site. The searcher
  guides the hill climbing; the judge is trained on the disjoint half and never
  sees the search. Candidates are reported under BOTH. The gap between them is
  the amount of the apparent gain that is overfitting to the searcher rather
  than a property of the sequence.

  Run stability. The pipeline is repeated under independent seeds and the
  overlap between proposal sets is measured. Low overlap means the proposals are
  sampling noise rather than a reproducible selection.

One thing these candidates are NOT: a test of generalisation. The motif is copied
from the wild type by construction, so they sit in the dense, well-measured
region of sequence space. That is correct for the cassette application, which
wants sites sharing a recognition element and differing elsewhere, but it means
their predicted probabilities are interpolation, not extrapolation.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a51_rna_binding.data import load_interactions, load_proteins, PROTEINS, BINDER_THRESHOLD  # noqa: E402
from a51_rna_binding import rungs as R  # noqa: E402
from a51_rna_binding.design import motif_inverse_fold, hill_climb, greedy_diverse  # noqa: E402


def cross(frame):
    out = []
    for p in PROTEINS:
        f = frame.copy()
        f["rbp"] = p
        out.append(f)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds-per-protein", type=int, default=120)
    ap.add_argument("--hill-steps", type=int, default=60)
    ap.add_argument("--per-protein", type=int, default=5)
    ap.add_argument("--min-novelty", type=int, default=5)
    ap.add_argument("--max-novelty", type=int, default=6,
                    help="stay inside the novelty band where the lift is validated")
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict to these proteins")
    ap.add_argument("--runs", type=int, default=3, help="independent runs for the stability check")
    ap.add_argument("--out", default="results/tables/design_motif.csv")
    args = ap.parse_args()

    import RNA
    import lightgbm as lgb
    from a51_rna_binding.models import _inner_split

    df = load_interactions()
    tbl = load_proteins()
    extra = {"rbp_table": tbl}
    X, _ = R.build(df, "L1_structure", extra, protein_mode="columns")
    lab = (df["y_raw"].to_numpy() > BINDER_THRESHOLD).astype(int)
    sites_all = df["site"].to_numpy()

    # searcher and judge are trained on disjoint halves of the SITES, so the
    # judge cannot have memorised anything the searcher used
    rng0 = np.random.default_rng(7)
    uniq_sites = np.unique(sites_all)
    half = set(rng0.permutation(uniq_sites)[: len(uniq_sites) // 2].tolist())
    in_a = np.isin(sites_all, list(half))
    print(f"searcher sites {in_a.sum()} rows, judge sites {(~in_a).sum()} rows, "
          f"site overlap {len(set(sites_all[in_a]) & set(sites_all[~in_a]))}")

    def train(mask, seed):
        val, sub = _inner_split(int(mask.sum()), sites_all[mask], seed)
        m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                               random_state=seed, n_jobs=-1, verbose=-1)
        Xm, lm = X[mask], lab[mask]
        m.fit(Xm[sub], lm[sub], eval_set=[(Xm[val], lm[val])],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
        return m

    clf = train(in_a, 0)        # searcher
    judge = train(~in_a, 1)     # judge, disjoint sites

    measured = df["site"].drop_duplicates().tolist()
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein

    wt = {r["name"]: (r["wt_binding_site_rna"], r["wt_binding_site_structure"])
          for _, r in tbl.iterrows()}

    def probs_for(seqs, struct, model=None):
        model = model or clf
        frame = pd.DataFrame({"aptamer_rna": seqs})
        frame["structure"] = struct
        frame["mfe"] = [RNA.fold(s)[1] for s in seqs]
        frame["site"] = frame["aptamer_rna"]
        cc = cross(frame)
        Xc, _ = R.build(cc, "L1_structure", extra, protein_mode="columns")
        cc["p"] = model.predict_proba(Xc)[:, 1]
        return cc.pivot_table(index="aptamer_rna", columns="rbp", values="p").loc[seqs]

    def score_with(model, target, seqs, struct):
        off = [p for p in PROTEINS if p != target]
        P = probs_for(list(seqs), struct, model)
        return (P[target] * (1 - P[off[0]]) * (1 - P[off[1]])).to_numpy()

    def ortho_score(target):
        off = [p for p in PROTEINS if p != target]
        struct = wt[target][1]

        def f(seqs):
            P = probs_for(list(seqs), struct)
            return (P[target] * (1 - P[off[0]]) * (1 - P[off[1]])).to_numpy()
        return f

    all_runs = []
    for run in range(args.runs):
        rng = np.random.default_rng(1000 + run)
        picks = []
        for t in (args.only or PROTEINS):
            wt_seq, wt_struct = wt[t]
            score_fn = ortho_score(t)

            seeds = []
            for _ in range(args.seeds_per_protein):
                s = motif_inverse_fold(wt_seq, wt_struct, rng)
                if s is not None:
                    seeds.append(s)
            seeds = list(dict.fromkeys(seeds))

            # independent seeds often converge on the same optimum, which would
            # make the score table's index non-unique
            improved = {}
            for s in seeds:
                best, sc = hill_climb(s, wt_struct, score_fn, rng, steps=args.hill_steps)
                if best not in improved or sc > improved[best]:
                    improved[best] = sc
            seqs = list(improved)
            if not seqs:
                continue

            P = probs_for(seqs, wt_struct)
            nov = process.cdist(seqs, measured, scorer=Levenshtein.distance,
                                workers=-1, dtype=np.uint8).min(axis=1)
            is_argmax = P.values.argmax(axis=1) == list(P.columns).index(t)
            ok = (nov >= args.min_novelty) & (nov <= args.max_novelty) & is_argmax
            score = np.array([improved[q] for q in seqs])
            if run == 0:
                print(f"  {t}: {len(seeds)} seeds -> {int(ok.sum())} eligible "
                      f"({args.min_novelty}-{args.max_novelty} edits from any measured "
                      f"site, and {t} is argmax)", flush=True)
            if ok.sum() == 0:
                continue
            sel = pd.DataFrame({"sequence": np.array(seqs)[ok], "score": score[ok],
                                "novelty": nov[ok]}).sort_values("score", ascending=False)
            keep = greedy_diverse(sel["sequence"].tolist(), sel["score"].to_numpy(),
                                  k=args.per_protein, min_dist=6)
            chosen = [sel.iloc[i]["sequence"] for i in keep]
            judge_scores = score_with(judge, t, chosen, wt_struct)
            # the same seeds scored by the judge, as the baseline the search
            # must beat for the gain to be real rather than score-fitting
            seed_judge = score_with(judge, t, list(dict.fromkeys(seeds))[:40], wt_struct)
            for i, seq in zip(keep, chosen):
                r = sel.loc[sel["sequence"] == seq].iloc[0]
                picks.append({
                    "run": run, "target": t, "sequence": seq,
                    "P_MS2": round(float(P.loc[seq, "MS2"]), 3),
                    "P_PP7": round(float(P.loc[seq, "PP7"]), 3),
                    "P_Qb": round(float(P.loc[seq, "Qb"]), 3),
                    "score_searcher": round(float(r["score"]), 4),
                    "score_judge": round(float(judge_scores[chosen.index(seq)]), 4),
                    "judge_seed_median": round(float(np.median(seed_judge)), 4),
                    "min_edit_to_measured": int(r["novelty"]),
                })
        all_runs.append(pd.DataFrame(picks))
        print(f"run {run}: {len(picks)} proposals", flush=True)

    out = pd.concat(all_runs, ignore_index=True)
    out.to_csv(ROOT / args.out, index=False)

    print("\n=== proposals, run 0 ===")
    r0 = out[out.run == 0]
    print(r0.drop(columns=["run"]).to_string(index=False))

    print("\n=== stability across independent runs ===")
    for t in PROTEINS:
        sets = [set(out[(out.run == r) & (out.target == t)]["sequence"]) for r in range(args.runs)]
        sets = [s for s in sets if s]
        if len(sets) < 2:
            print(f"  {t}: too few runs produced proposals")
            continue
        inter = set.intersection(*sets)
        union = set.union(*sets)
        print(f"  {t}: {len(inter)} sequences shared by all {len(sets)} runs, "
              f"{len(union)} distinct overall  (Jaccard {len(inter)/len(union):.2f})")
    print("\nLow overlap means the proposals are sampling noise rather than a "
          "reproducible selection.")

    print("\n=== searcher versus judge (how much of the gain is score-fitting) ===")
    for t in PROTEINS:
        g = out[out.target == t]
        if g.empty:
            continue
        print(f"  {t}: searcher {g.score_searcher.mean():.4f}   "
              f"judge {g.score_judge.mean():.4f}   "
              f"judge on unoptimised seeds {g.judge_seed_median.median():.4f}")
    print("  If the judge rates optimised candidates no better than unoptimised "
          "seeds, the search gained nothing real.")
    print(f"\nwrote {ROOT / args.out}")


if __name__ == "__main__":
    main()
