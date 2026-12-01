"""End-to-end fine-tuning of an RNA language model.

This exists to test the falsifier we attached to our own negative result. Frozen
RNA-FM embeddings do not help, and *costs* a tree model 0.03-0.047. The obvious
objection is that freezing is the problem: a pretrained encoder that never adapts
to the assay cannot be expected to beat features built for it. So here the
encoder is trained.

If fine-tuning clears L1 structure, our headline negative result is wrong and we
say so. If it does not, the negative result survives the strongest test we can
afford.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class FineTuneConfig:
    model_name: str = "multimolecule/rnafm"
    epochs: int = 6
    batch_size: int = 48
    lr_head: float = 3e-4
    lr_encoder: float = 2e-5
    weight_decay: float = 0.01
    dropout: float = 0.1
    patience: int = 2
    val_frac: float = 0.12
    max_grad_norm: float = 1.0
    seed: int = 0
    device: str | None = None
    trainable_layers: int = 0  # 0 = whole encoder; N = only the top N blocks


def pick_device(requested: str | None = None) -> str:
    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class RnaLmRegressor(nn.Module):
    """Pretrained RNA encoder + a small head, conditioned on the protein.

    The protein enters at the head rather than the encoder: with three proteins
    there is nothing to learn about protein sequence, and putting a 3-way
    one-hot through a 100M-parameter encoder would only waste capacity.
    """

    def __init__(self, model_name: str, n_protein: int = 3, dropout: float = 0.1,
                 trainable_layers: int = 0):
        super().__init__()
        from multimolecule import RnaFmModel

        self.encoder = RnaFmModel.from_pretrained(model_name)
        if trainable_layers > 0:
            # Full fine-tuning of a 100M encoder is prohibitively slow on MPS for
            # 27-token inputs: the GPU is starved and kernel-launch overhead
            # dominates. Freezing the lower blocks tests the same hypothesis --
            # does adapting the encoder beat freezing it -- at a fraction of the
            # cost, and the top blocks are where task-specific adaptation happens.
            for param in self.encoder.parameters():
                param.requires_grad = False
            blocks = self.encoder.encoder.layer
            for block in blocks[-trainable_layers:]:
                for param in block.parameters():
                    param.requires_grad = True
        hidden = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(hidden * 2 + n_protein, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, input_ids, attention_mask, nt_mask, protein):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state

        # Mean- and max-pool over real nucleotides only. Special tokens and
        # padding carry no sequence information and would dilute the mean.
        m = nt_mask.unsqueeze(-1).float()
        summed = (h * m).sum(dim=1)
        counts = m.sum(dim=1).clamp(min=1.0)
        mean_pool = summed / counts
        max_pool = h.masked_fill(nt_mask.unsqueeze(-1) == 0, -1e4).max(dim=1).values

        z = torch.cat([mean_pool, max_pool, protein], dim=-1)
        return self.head(z).squeeze(-1)


def encode_sequences(seqs: list[str], model_name: str):
    """Tokenise each unique sequence once; return ids, attention and nt masks."""
    from multimolecule import RnaTokenizer

    tok = RnaTokenizer.from_pretrained(model_name)
    enc = tok(seqs, return_tensors="pt", padding=True)
    ids = enc["input_ids"]
    attn = enc["attention_mask"]

    # nucleotide positions are 1..len(seq); index 0 is <cls>, then <eos>, then pad
    nt = torch.zeros_like(ids, dtype=torch.bool)
    for i, s in enumerate(seqs):
        nt[i, 1 : len(s) + 1] = True
    return ids, attn, nt


def fit_predict_fold(
    train_idx: np.ndarray, test_idx: np.ndarray,
    seq_code: np.ndarray, ids, attn, nt, protein: np.ndarray, y: np.ndarray,
    cfg: FineTuneConfig, verbose: bool = True,
) -> np.ndarray:
    """Train on the fold's training rows and predict its test rows."""
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    model = RnaLmRegressor(
        cfg.model_name, protein.shape[1], cfg.dropout, cfg.trainable_layers
    ).to(device)
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    groups = [{"params": model.head.parameters(), "lr": cfg.lr_head}]
    if enc_params:
        groups.insert(0, {"params": enc_params, "lr": cfg.lr_encoder})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if verbose:
        print(f"    trainable parameters: {n_train/1e6:.1f}M", flush=True)

    # inner validation slice, grouped by sequence so it mirrors the outer split
    tr_seqs = np.unique(seq_code[train_idx])
    val_seqs = set(rng.permutation(tr_seqs)[: max(1, int(len(tr_seqs) * cfg.val_frac))].tolist())
    is_val = np.array([s in val_seqs for s in seq_code[train_idx]])
    fit_idx, val_idx = train_idx[~is_val], train_idx[is_val]

    ids, attn, nt = ids.to(device), attn.to(device), nt.to(device)
    prot_t = torch.from_numpy(protein).float().to(device)
    y_t = torch.from_numpy(y).float().to(device)
    seq_t = torch.from_numpy(seq_code).long().to(device)

    n_steps = int(np.ceil(len(fit_idx) / cfg.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups],
        total_steps=cfg.epochs * n_steps, pct_start=0.15,
    )

    def run(idx: np.ndarray, train: bool) -> np.ndarray:
        model.train(train)
        preds = np.zeros(len(idx), dtype=np.float32)
        order = rng.permutation(len(idx)) if train else np.arange(len(idx))
        for start in range(0, len(idx), cfg.batch_size):
            sel = idx[order[start : start + cfg.batch_size]]
            s = seq_t[sel]
            with torch.set_grad_enabled(train):
                out = model(ids[s], attn[s], nt[s], prot_t[sel])
                loss = nn.functional.mse_loss(out, y_t[sel])
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()
                sched.step()
            else:
                preds[order[start : start + cfg.batch_size]] = out.detach().cpu().numpy()
        return preds

    best_r, best_state, bad = -np.inf, None, 0
    for ep in range(cfg.epochs):
        run(fit_idx, True)
        vp = run(val_idx, False)
        vy = y[val_idx]
        r = float(np.corrcoef(vp, vy)[0, 1]) if np.std(vp) > 1e-8 else -1.0
        if verbose:
            print(f"    epoch {ep+1}/{cfg.epochs}  val r={r:.4f}", flush=True)
        if r > best_r:
            best_r, bad = r, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                if verbose:
                    print(f"    early stop at epoch {ep+1}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return run(test_idx, False)
