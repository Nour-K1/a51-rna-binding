"""L4: predicted chemical reactivity from RibonanzaNet.

Why this is not another L2. The ViennaRNA ensemble rung added nothing, and in
hindsight it could not have: it is the same nearest-neighbour thermodynamic
model that produced the dot-bracket already shipped in the CSV, so it was
re-deriving information we already had.

Chemical reactivity is a different kind of quantity. RibonanzaNet is trained on
roughly a million real chemical-probing profiles, so its output is an
*experimental* prior rather than a free-energy calculation. DMS reports N1-A and
N3-C accessibility; 2A3 reports backbone flexibility. Neither is a function of
the folding energy alone.

It is also the right physical quantity for this assay. A coat protein contacts
bases that are exposed, and reactivity is close to a direct readout of which
bases those are -- including the ones a binary paired/unpaired call gets wrong,
such as a nominally paired base at the end of a frayed helix.

We take the model's own heads, not its hidden states: `logits_dms`, `logits_2a3`
and the learned pairing matrix `logits_ss`.
"""
from __future__ import annotations

import numpy as np

from .features import find_hairpin_loop, loop_offsets, parse_pairs

MODEL = "multimolecule/ribonanzanet"
PROFILE_SPAN = list(range(-9, 10))   # loop-anchored offsets we keep


def _device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def predict_reactivity(seqs: list[str], batch_size: int = 64, verbose: bool = True):
    """Per-nucleotide DMS and 2A3 reactivity, plus the learned pairing matrix."""
    import torch
    import multimolecule as mm
    from multimolecule import RnaTokenizer

    dev = _device()
    tok = RnaTokenizer.from_pretrained(MODEL)
    model = mm.RibonanzaNetForSecondaryStructurePrediction.from_pretrained(MODEL)
    model = model.to(dev).eval()

    max_len = max(len(s) for s in seqs)
    dms = np.full((len(seqs), max_len), np.nan, dtype=np.float32)
    a23 = np.full((len(seqs), max_len), np.nan, dtype=np.float32)
    ss = np.zeros((len(seqs), max_len, max_len), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, len(seqs), batch_size):
            chunk = seqs[start : start + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True)
            enc = {k: v.to(dev) for k, v in enc.items()}
            out = model(**enc)
            d = out["logits_dms"].squeeze(-1).float().cpu().numpy()
            a = out["logits_2a3"].squeeze(-1).float().cpu().numpy()
            s = out["logits_ss"].squeeze(-1).float().cpu().numpy()
            for j, seq in enumerate(chunk):
                n = len(seq)
                # these heads emit one value per nucleotide already, with no
                # <cls>/<eos> row to strip -- index p IS nucleotide p
                dms[start + j, :n] = d[j, :n]
                a23[start + j, :n] = a[j, :n]
                ss[start + j, :n, :n] = s[j, :n, :n]
            if verbose and start % (batch_size * 20) == 0:
                print(f"  {start}/{len(seqs)}", flush=True)
    return dms, a23, ss


def reactivity_features(
    seqs: list[str], structures: list[str], dms: np.ndarray, a23: np.ndarray,
    ss: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Loop-anchored reactivity profiles and accessibility contrasts."""
    n = len(seqs)
    span = PROFILE_SPAN
    idx = {o: k for k, o in enumerate(span)}

    prof_d = np.zeros((n, len(span)), dtype=np.float32)
    prof_a = np.zeros((n, len(span)), dtype=np.float32)
    prof_p = np.zeros((n, len(span)), dtype=np.float32)   # learned pairing by offset
    scal = np.zeros((n, 12), dtype=np.float32)

    for r, (seq, st) in enumerate(zip(seqs, structures)):
        L = len(seq)
        off = loop_offsets(st)
        ls, le = find_hairpin_loop(st)
        pairs = parse_pairs(st)
        d, a = dms[r, :L], a23[r, :L]
        paired_prob = ss[r, :L, :L].sum(axis=1)

        for p in range(L):
            o = int(off[p])
            if o in idx:
                prof_d[r, idx[o]] = d[p]
                prof_a[r, idx[o]] = a[p]
                prof_p[r, idx[o]] = paired_prob[p]

        loop_mask = np.zeros(L, dtype=bool)
        if ls >= 0:
            loop_mask[ls : le + 1] = True
        stem_mask = ~loop_mask

        lm_d = float(d[loop_mask].mean()) if loop_mask.any() else 0.0
        sm_d = float(d[stem_mask].mean()) if stem_mask.any() else 0.0
        lm_a = float(a[loop_mask].mean()) if loop_mask.any() else 0.0
        sm_a = float(a[stem_mask].mean()) if stem_mask.any() else 0.0

        # does the learned matrix agree with the thermodynamic dot-bracket?
        called = (pairs >= 0).astype(np.float32)
        agree = float(np.mean(np.abs(paired_prob - called)))

        scal[r] = [
            float(d.mean()), float(a.mean()), float(d.std()), float(a.std()),
            lm_d, sm_d, lm_d - sm_d,          # loop-vs-stem accessibility contrast
            lm_a, sm_a, lm_a - sm_a,
            float(paired_prob.mean()), agree,
        ]

    names = (
        [f"dms_off{o:+d}" for o in span]
        + [f"a23_off{o:+d}" for o in span]
        + [f"sspair_off{o:+d}" for o in span]
        + ["dms_mean", "a23_mean", "dms_sd", "a23_sd",
           "dms_loop", "dms_stem", "dms_loop_minus_stem",
           "a23_loop", "a23_stem", "a23_loop_minus_stem",
           "ss_paired_mean", "ss_vs_dotbracket_disagreement"]
    )
    return np.hstack([prof_d, prof_a, prof_p, scal]), names
