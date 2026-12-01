"""L3: frozen RNA language model embeddings.

Two things make this rung non-obvious, and both are tested rather than assumed.

1. These sites are 14-27 nt.  RNA language models are trained on ncRNA and mRNA
   that are hundreds of nucleotides long, so a bare hairpin fragment is well
   outside the distribution the model was fitted to.  We therefore embed the
   aptamer *in its construct context* (prefix + aptamer + suffix) as well as
   bare, and compare: `context=True` is the hypothesis that native flanks move
   the input back towards the training distribution.

2. Mean pooling over a 19-nt window throws away exactly the positional detail
   that decides binding.  We keep a loop-anchored slice of per-residue states
   alongside the mean.
"""
from __future__ import annotations

import numpy as np

from .features import loop_offsets, MAX_STEM

DEFAULT_MODEL = "multimolecule/rnafm"

# multimolecule exposes one model class per architecture
MODEL_CLASSES = {
    "multimolecule/rnafm": "RnaFmModel",
    "multimolecule/rinalmo": "RiNALMoModel",
    "multimolecule/ribonanzanet": "RibonanzaNetModel",
}


def _load(model_name: str):
    """Return (tokenizer, model) for any supported multimolecule checkpoint."""
    import multimolecule  # noqa: F401  (registers the architectures)
    from multimolecule import RnaTokenizer

    cls_name = MODEL_CLASSES.get(model_name)
    if cls_name is None:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(model_name, trust_remote_code=False)
    else:
        import multimolecule as mm
        model = getattr(mm, cls_name).from_pretrained(model_name)
    return RnaTokenizer.from_pretrained(model_name), model


def _device():
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def embed_sequences(
    seqs: list[str], model_name: str = DEFAULT_MODEL, batch_size: int = 64,
    device: str | None = None, verbose: bool = True,
) -> np.ndarray:
    """Per-residue hidden states for each sequence, as a padded array.

    Returns (n_seqs, max_len, hidden).  Special tokens are stripped so that
    index p corresponds to nucleotide p of the input.
    """
    import torch

    device = device or _device()
    tok, model = _load(model_name)
    model = model.to(device).eval()

    max_len = max(len(s) for s in seqs)
    hidden = model.config.hidden_size
    out = np.zeros((len(seqs), max_len, hidden), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, len(seqs), batch_size):
            chunk = seqs[start : start + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            states = model(**enc).last_hidden_state.float().cpu().numpy()
            for j, s in enumerate(chunk):
                # multimolecule adds <cls> at 0 and <eos> after the sequence
                out[start + j, : len(s)] = states[j, 1 : len(s) + 1]
            if verbose and start % (batch_size * 20) == 0:
                print(f"  {start}/{len(seqs)}", flush=True)
    return out


def pool_embeddings(
    per_res: np.ndarray, seqs: list[str], structures: list[str],
    offset_window: int = 6, n_components: int = 128,
) -> tuple[np.ndarray, list[str]]:
    """Mean pool + loop-anchored positional slices, then PCA down to a usable width.

    Without the loop-anchored slices this rung would only ever see an average
    over the hairpin, which is precisely the information-destroying step that
    makes language model features look useless on short structured RNA.
    """
    n, _, hidden = per_res.shape
    lengths = np.array([len(s) for s in seqs])

    mask = np.zeros(per_res.shape[:2], dtype=bool)
    for i, L in enumerate(lengths):
        mask[i, :L] = True
    mean_emb = (per_res * mask[:, :, None]).sum(axis=1) / lengths[:, None]

    offsets = list(range(-offset_window, offset_window + 1))
    slices = np.zeros((n, len(offsets), hidden), dtype=np.float32)
    for i, st in enumerate(structures):
        off = loop_offsets(st)
        for k, o in enumerate(offsets):
            pos = np.nonzero(off == o)[0]
            if pos.size:
                slices[i, k] = per_res[i, pos].mean(axis=0)

    X = np.hstack([mean_emb, slices.reshape(n, -1)])

    # PCA: 13 x 640 + 640 columns is far wider than 9,850 sites can support.
    Xc = X - X.mean(axis=0)
    n_components = min(n_components, min(Xc.shape) - 1)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt[:n_components].T
    return Z.astype(np.float32), [f"lm_pc{i}" for i in range(n_components)]
