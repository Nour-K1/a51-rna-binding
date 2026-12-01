"""A 1D convolutional baseline — the architecture this problem is usually solved with.

Katz et al. fitted deep networks to this data and reached r ~ 0.5, and the brief
notes several architectures gave the same answer. A CNN over one-hot sequence is
the reference design for sequence-to-function prediction (DeepBind, Basset), so
leaving it out of the ladder left a hole exactly where a reviewer would look.

It also fills the gap in our leakage dose-response. Ridge shows none, boosting
+0.028 and the graph network +0.035; a CNN sits between them in capacity and in
how freely it can memorise an individual site.

Structure enters as extra input channels rather than as a separate branch: a
paired/unpaired flag and a loop-anchored positional embedding, so the network
gets the same information L1 hands the trees, in the form a convolution can use.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .features import BASES, parse_pairs, loop_offsets

MAX_OFFSET = 12
N_OFFSET_BINS = 2 * MAX_OFFSET + 3


@dataclass
class CnnConfig:
    channels: int = 128
    kernel: int = 5
    layers: int = 3
    dropout: float = 0.15
    epochs: int = 80
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 10
    val_frac: float = 0.12
    seed: int = 0
    device: str | None = None
    use_structure: bool = True


def encode(seqs: list[str], structures: list[str], use_structure: bool = True):
    """One-hot plus, optionally, paired flag and loop-anchored position bins."""
    n = len(seqs)
    L = max(len(s) for s in seqs)
    onehot = np.zeros((n, 4, L), dtype=np.float32)
    paired = np.zeros((n, 1, L), dtype=np.float32)
    offbin = np.zeros((n, L), dtype=np.int64)
    mask = np.zeros((n, 1, L), dtype=np.float32)

    for i, (seq, st) in enumerate(zip(seqs, structures)):
        m = len(seq)
        mask[i, 0, :m] = 1.0
        pr = parse_pairs(st)
        off = loop_offsets(st)
        for p, ch in enumerate(seq):
            b = BASES.find(ch)
            if b >= 0:
                onehot[i, b, p] = 1.0
            if use_structure:
                paired[i, 0, p] = 1.0 if pr[p] >= 0 else 0.0
                offbin[i, p] = int(np.clip(off[p], -MAX_OFFSET, MAX_OFFSET)) + MAX_OFFSET + 1
    return (torch.from_numpy(onehot), torch.from_numpy(paired),
            torch.from_numpy(offbin), torch.from_numpy(mask))


class RnaCnn(nn.Module):
    def __init__(self, cfg: CnnConfig, n_protein: int = 3):
        super().__init__()
        c = cfg.channels
        self.use_structure = cfg.use_structure
        in_ch = 4 + (1 + 16 if cfg.use_structure else 0)
        self.off_emb = nn.Embedding(N_OFFSET_BINS, 16, padding_idx=0)

        blocks = []
        prev = in_ch
        for i in range(cfg.layers):
            blocks += [
                nn.Conv1d(prev, c, cfg.kernel, padding=cfg.kernel // 2),
                nn.BatchNorm1d(c),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
            ]
            prev = c
        self.conv = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Linear(2 * c + n_protein, c), nn.GELU(),
            nn.Dropout(cfg.dropout), nn.Linear(c, 1),
        )

    def forward(self, onehot, paired, offbin, mask, protein):
        x = onehot
        if self.use_structure:
            emb = self.off_emb(offbin).transpose(1, 2)   # (B, 16, L)
            x = torch.cat([x, paired, emb], dim=1)
        h = self.conv(x) * mask
        denom = mask.sum(dim=2).clamp(min=1.0)
        mean_pool = h.sum(dim=2) / denom
        max_pool = h.masked_fill(mask == 0, -1e4).max(dim=2).values
        return self.head(torch.cat([mean_pool, max_pool, protein], dim=-1)).squeeze(-1)


def fit_predict_fold(
    train_idx, test_idx, seq_code, tensors, protein, y, cfg: CnnConfig, verbose=True
) -> np.ndarray:
    from .finetune import pick_device

    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    onehot, paired, offbin, mask = (t.to(device) for t in tensors)
    prot_t = torch.from_numpy(protein).float().to(device)
    y_t = torch.from_numpy(y.astype(np.float32)).to(device)
    seq_t = torch.from_numpy(seq_code.copy()).long().to(device)

    model = RnaCnn(cfg, protein.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    tr_seqs = np.unique(seq_code[train_idx])
    val_seqs = set(rng.permutation(tr_seqs)[: max(1, int(len(tr_seqs) * cfg.val_frac))].tolist())
    is_val = np.array([s in val_seqs for s in seq_code[train_idx]])
    fit_idx, val_idx = train_idx[~is_val], train_idx[is_val]

    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, pct_start=0.2,
        total_steps=cfg.epochs * int(np.ceil(len(fit_idx) / cfg.batch_size)),
    )

    def run(idx, train):
        model.train(train)
        preds = np.zeros(len(idx), dtype=np.float32)
        order = rng.permutation(len(idx)) if train else np.arange(len(idx))
        for s0 in range(0, len(idx), cfg.batch_size):
            sel = idx[order[s0 : s0 + cfg.batch_size]]
            g = seq_t[sel]
            with torch.set_grad_enabled(train):
                out = model(onehot[g], paired[g], offbin[g], mask[g], prot_t[sel])
                loss = nn.functional.mse_loss(out, y_t[sel])
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            else:
                preds[order[s0 : s0 + cfg.batch_size]] = out.detach().cpu().numpy()
        return preds

    best_r, best_state, bad = -np.inf, None, 0
    for ep in range(cfg.epochs):
        run(fit_idx, True)
        vp = run(val_idx, False)
        r = float(np.corrcoef(vp, y[val_idx])[0, 1]) if np.std(vp) > 1e-8 else -1.0
        if r > best_r:
            best_r, bad = r, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if verbose and (ep % 20 == 0 or bad >= cfg.patience):
            print(f"    epoch {ep+1}/{cfg.epochs} val r={r:.4f} (best {best_r:.4f})", flush=True)
        if bad >= cfg.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return run(test_idx, False)
