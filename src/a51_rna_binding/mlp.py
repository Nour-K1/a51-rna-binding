"""Multilayer perceptron over the L1 feature vector.

A gap in our architecture sweep: we tested a convolutional network over the
sequence and a graph network over the base-pair graph, but never a plain MLP on
the same feature vector the trees receive. Independent analysis on this dataset
reports MLPs beating boosted trees on protein specificity by 0.02-0.07, which is
precisely the axis where our model is weakest, so the omission mattered.

Two variants:

  "flat"        one trunk, protein one-hot concatenated to the input.
  "multi-head"  a shared trunk over RNA features only, then a common response
                plus three protein-specific corrections constrained to sum to
                zero. This separates "is this RNA bindable" from "which protein
                binds it" in the architecture rather than leaving the network to
                discover the split. Labels for unmeasured pairs are masked.

The multi-head variant cannot predict an unseen protein, so it is not evaluated
on the leave-one-protein-out splits.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

PROTEIN_ORDER = ("MS2", "PP7", "Qb")


@dataclass
class MlpConfig:
    hidden: tuple[int, ...] = (1024, 512)
    dropout: float = 0.3
    epochs: int = 120
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 15
    val_frac: float = 0.15
    seed: int = 0
    device: str | None = None
    standardize: bool = True


class FlatMlp(nn.Module):
    def __init__(self, n_in: int, cfg: MlpConfig):
        super().__init__()
        layers, prev = [], n_in
        for h in cfg.hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(cfg.dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, protein_idx=None):
        return self.net(x).squeeze(-1)


class MultiHeadMlp(nn.Module):
    """Shared RNA response plus zero-sum protein corrections."""

    def __init__(self, n_in: int, cfg: MlpConfig, n_protein: int = 3):
        super().__init__()
        layers, prev = [], n_in
        for h in cfg.hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(cfg.dropout)]
            prev = h
        self.trunk = nn.Sequential(*layers)
        self.shared = nn.Linear(prev, 1)
        self.corrections = nn.Linear(prev, n_protein)

    def forward(self, x, protein_idx):
        h = self.trunk(x)
        common = self.shared(h).squeeze(-1)
        corr = self.corrections(h)
        # constrain the corrections to sum to zero so the split is identifiable:
        # without it the trunk could put an arbitrary constant in either term
        corr = corr - corr.mean(dim=1, keepdim=True)
        picked = corr.gather(1, protein_idx.unsqueeze(1)).squeeze(1)
        return common + picked


def fit_predict_fold(
    train_idx, test_idx, X, y, protein_idx, cfg: MlpConfig,
    variant: str = "flat", groups=None, verbose: bool = False,
) -> np.ndarray:
    from .finetune import pick_device

    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    Xtr_raw = X[train_idx]
    if cfg.standardize:
        mu = Xtr_raw.mean(axis=0)
        sd = Xtr_raw.std(axis=0)
        sd[sd < 1e-8] = 1.0
    else:
        mu, sd = 0.0, 1.0

    Xt = torch.from_numpy(((X - mu) / sd).astype(np.float32)).to(device)
    yt = torch.from_numpy(y.astype(np.float32)).to(device)
    pi = torch.from_numpy(protein_idx.astype(np.int64)).to(device)

    model_cls = FlatMlp if variant == "flat" else MultiHeadMlp
    model = model_cls(Xt.shape[1], cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # inner validation grouped the same way as the outer split
    if groups is not None:
        uniq = rng.permutation(np.unique(groups))
        n_val_target = max(1, int(len(uniq) * cfg.val_frac))
        val_groups = set(uniq[:n_val_target].tolist())
        is_val = np.isin(groups, list(val_groups))
    else:
        is_val = rng.random(len(train_idx)) < cfg.val_frac
    fit_idx, val_idx = train_idx[~is_val], train_idx[is_val]

    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, pct_start=0.25,
        total_steps=cfg.epochs * max(1, int(np.ceil(len(fit_idx) / cfg.batch_size))))

    def run(idx, train):
        model.train(train)
        preds = np.zeros(len(idx), dtype=np.float32)
        order = rng.permutation(len(idx)) if train else np.arange(len(idx))
        for s0 in range(0, len(idx), cfg.batch_size):
            sel = idx[order[s0 : s0 + cfg.batch_size]]
            if train and len(sel) < 3:
                continue
            with torch.set_grad_enabled(train):
                out = model(Xt[sel], pi[sel])
                loss = nn.functional.mse_loss(out, yt[sel])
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
        if verbose and ep % 30 == 0:
            print(f"      epoch {ep+1}/{cfg.epochs} val r={r:.4f} (best {best_r:.4f})", flush=True)
        if bad >= cfg.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return run(test_idx, False)
