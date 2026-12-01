"""L2: thermodynamic ensemble features from ViennaRNA.

The dataset already ships the MFE structure and its energy, so a model given
only those sees the fold as a single certainty.  The ensemble says something the
file cannot: how *reliably* the site folds that way.  Two hairpins with the same
MFE structure can differ sharply in whether they actually adopt it, and a site
that only sometimes folds correctly should only sometimes be bound.

The term that matters most here is `prob_target`: the Boltzmann probability of
the designed structure itself.  That is a direct, physical statement about
whether the molecule does what the designer intended.
"""
from __future__ import annotations

import numpy as np

from .features import find_hairpin_loop, MAX_STEM

FEATURE_NAMES = [
    "ens_free_energy", "ens_diversity", "mfe_recomputed", "prob_mfe", "prob_target",
    "delta_G_target_minus_mfe", "mean_unpaired_prob", "mean_pos_entropy",
    "loop_unpaired_prob", "loop_entropy", "stem_paired_prob", "stem_entropy",
    "frac_high_confidence",
] + [f"bpp_d{d}" for d in range(1, MAX_STEM + 1)]


def ensemble_features(seq: str, target_structure: str) -> np.ndarray:
    """Ensemble descriptors for one sequence, given its designed structure."""
    import RNA

    n = len(seq)
    fc = RNA.fold_compound(seq)
    mfe_struct, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, ens_fe = fc.pf()

    ens_div = fc.mean_bp_distance()
    kT = 0.6163207755  # kcal/mol at 37 C
    prob_mfe = float(np.exp(-(mfe - ens_fe) / kT))
    e_target = fc.eval_structure(target_structure)
    prob_target = float(np.exp(-(e_target - ens_fe) / kT))

    # base-pair probability matrix (ViennaRNA is 1-indexed)
    bpp = np.zeros((n + 1, n + 1), dtype=float)
    mat = fc.bpp()
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            p = mat[i][j]
            if p:
                bpp[i, j] = bpp[j, i] = p

    paired = bpp[1:, 1:].sum(axis=1)
    paired = np.clip(paired, 0.0, 1.0)
    unpaired = 1.0 - paired

    # positional (Shannon) entropy over pairing partners
    entropy = np.zeros(n)
    for i in range(n):
        ps = np.append(bpp[i + 1, 1:], unpaired[i])
        ps = ps[ps > 1e-12]
        entropy[i] = float(-(ps * np.log(ps)).sum())

    ls, le = find_hairpin_loop(target_structure)
    if ls >= 0:
        loop_idx = np.arange(ls, le + 1)
        stem_mask = np.ones(n, dtype=bool)
        stem_mask[loop_idx] = False
    else:
        loop_idx = np.arange(0)
        stem_mask = np.ones(n, dtype=bool)

    loop_unpaired = float(unpaired[loop_idx].mean()) if loop_idx.size else 0.0
    loop_entropy = float(entropy[loop_idx].mean()) if loop_idx.size else 0.0
    stem_paired = float(paired[stem_mask].mean()) if stem_mask.any() else 0.0
    stem_entropy = float(entropy[stem_mask].mean()) if stem_mask.any() else 0.0

    # pairing confidence at each distance from the loop, on the 5' side
    bpp_by_d = np.zeros(MAX_STEM)
    if ls >= 0:
        from .features import parse_pairs
        pairs = parse_pairs(target_structure)
        for d in range(1, MAX_STEM + 1):
            p_i = ls - d
            if p_i < 0:
                break
            q = pairs[p_i]
            if q >= 0:
                bpp_by_d[d - 1] = bpp[p_i + 1, q + 1]

    vals = [
        ens_fe, ens_div, mfe, prob_mfe, prob_target, e_target - mfe,
        float(unpaired.mean()), float(entropy.mean()),
        loop_unpaired, loop_entropy, stem_paired, stem_entropy,
        float((entropy < 0.2).mean()),
    ]
    return np.asarray(vals + bpp_by_d.tolist(), dtype=np.float32)


def compute_for_sites(seqs: list[str], structures: list[str], verbose: bool = True) -> np.ndarray:
    out = np.zeros((len(seqs), len(FEATURE_NAMES)), dtype=np.float32)
    for i, (s, st) in enumerate(zip(seqs, structures)):
        out[i] = ensemble_features(s, st)
        if verbose and i % 2000 == 0:
            print(f"  {i}/{len(seqs)}", flush=True)
    return out
