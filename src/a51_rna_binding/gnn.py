"""A graph neural network over the base-pair graph.

This is the "graphs" direction from the problem statement: nucleotides as nodes,
backbone and base pairs as edges. The appeal is that the graph *carries* the
pairing a sequence model has to rediscover, and it makes a 19-nt and a 25-nt
site the same kind of object -- the same argument that motivated our
loop-anchored features, but expressed in the model instead of the features.

Sites are at most 27 nt, so a dense adjacency per sequence is 27x27 and message
passing is a batched matmul. No graph library is needed and the whole model is
well under a million parameters, which matters: with 9,850 distinct sites,
anything larger would simply memorise.

Backbone and base-pair edges get separate weight matrices, because "next along
the chain" and "paired with" are different relations and averaging them would
throw away exactly the structure we came for.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .features import BASES, parse_pairs, loop_offsets

MAX_OFFSET = 12
N_OFFSET_BINS = 2 * MAX_OFFSET + 3  # clipped offsets, plus a padding bin


@dataclass
class GnnConfig:
    hidden: int = 128
    layers: int = 4
    dropout: float = 0.1
    epochs: int = 60
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 8
    val_frac: float = 0.12
    seed: int = 0
    device: str | None = None


def build_graphs(seqs: list[str], structures: list[str]):
    """Pack sites into padded node features and two adjacency stacks."""
    n = len(seqs)
    L = max(len(s) for s in seqs)

    base = np.zeros((n, L), dtype=np.int64)        # 0 = pad, 1..4 = ACGU
    offbin = np.zeros((n, L), dtype=np.int64)      # 0 = pad
    paired = np.zeros((n, L), dtype=np.float32)
    mask = np.zeros((n, L), dtype=np.float32)
    A_bb = np.zeros((n, L, L), dtype=np.float32)
    A_bp = np.zeros((n, L, L), dtype=np.float32)

    for i, (seq, st) in enumerate(zip(seqs, structures)):
        m = len(seq)
        pairs = parse_pairs(st)
        off = loop_offsets(st)
        mask[i, :m] = 1.0
        for p, ch in enumerate(seq):
            b = BASES.find(ch)
            base[i, p] = (b + 1) if b >= 0 else 0
            offbin[i, p] = int(np.clip(off[p], -MAX_OFFSET, MAX_OFFSET)) + MAX_OFFSET + 1
            paired[i, p] = 1.0 if pairs[p] >= 0 else 0.0
        for p in range(m - 1):
            A_bb[i, p, p + 1] = A_bb[i, p + 1, p] = 1.0
        for p in range(m):
            q = pairs[p]
            if q >= 0:
                A_bp[i, p, q] = 1.0

    # row-normalise so a node's message is a mean, not a sum
    for A in (A_bb, A_bp):
        deg = A.sum(axis=2, keepdims=True)
        np.divide(A, deg, out=A, where=deg > 0)

    return (
        torch.from_numpy(base), torch.from_numpy(offbin), torch.from_numpy(paired),
        torch.from_numpy(mask), torch.from_numpy(A_bb), torch.from_numpy(A_bp),
    )


class RnaGnn(nn.Module):
    def __init__(self, cfg: GnnConfig, n_protein: int = 3):
        super().__init__()
        h = cfg.hidden
        self.base_emb = nn.Embedding(5, h // 2, padding_idx=0)
        self.off_emb = nn.Embedding(N_OFFSET_BINS, h // 2, padding_idx=0)
        self.in_proj = nn.Linear(h + 1, h)

        self.self_w = nn.ModuleList(nn.Linear(h, h) for _ in range(cfg.layers))
        self.bb_w = nn.ModuleList(nn.Linear(h, h) for _ in range(cfg.layers))
        self.bp_w = nn.ModuleList(nn.Linear(h, h) for _ in range(cfg.layers))
        self.norms = nn.ModuleList(nn.LayerNorm(h) for _ in range(cfg.layers))
        self.drop = nn.Dropout(cfg.dropout)

        self.head = nn.Sequential(
            nn.Linear(2 * h + n_protein, h), nn.GELU(),
            nn.Dropout(cfg.dropout), nn.Linear(h, 1),
        )

    def forward(self, base, offbin, paired, mask, A_bb, A_bp, protein):
        x = torch.cat([self.base_emb(base), self.off_emb(offbin)], dim=-1)
        x = torch.cat([x, paired.unsqueeze(-1)], dim=-1)
        h = self.in_proj(x)

        m = mask.unsqueeze(-1)
        for sw, bw, pw, norm in zip(self.self_w, self.bb_w, self.bp_w, self.norms):
            msg = sw(h) + bw(torch.bmm(A_bb, h)) + pw(torch.bmm(A_bp, h))
            h = norm(h + self.drop(torch.nn.functional.gelu(msg))) * m

        summed = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        maxed = h.masked_fill(m == 0, -1e4).max(dim=1).values
        return self.head(torch.cat([summed, maxed, protein], dim=-1)).squeeze(-1)


def fit_predict_fold(
    train_idx, test_idx, seq_code, graphs, protein, y, cfg: GnnConfig, verbose=True
) -> np.ndarray:
    from .finetune import pick_device

    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    base, offbin, paired, mask, A_bb, A_bp = (g.to(device) for g in graphs)
    prot_t = torch.from_numpy(protein).float().to(device)
    y_t = torch.from_numpy(y).float().to(device)
    seq_t = torch.from_numpy(seq_code.copy()).long().to(device)

    model = RnaGnn(cfg, protein.shape[1]).to(device)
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
                out = model(base[g], offbin[g], paired[g], mask[g],
                            A_bb[g], A_bp[g], prot_t[sel])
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
        if verbose and (ep % 10 == 0 or bad >= cfg.patience):
            print(f"    epoch {ep+1}/{cfg.epochs} val r={r:.4f} (best {best_r:.4f})", flush=True)
        if bad >= cfg.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return run(test_idx, False)
