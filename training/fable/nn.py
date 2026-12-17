"""Neural networks (PyTorch), GPU-accelerated.

TabularMLP   : scores one piece from its (context-windowed) feature row. Residual MLP with
               LayerNorm + dropout, AdamW, one-cycle LR, label smoothing, early stopping on
               validation PR-AUC. Mixed precision (bf16/fp16) on CUDA.
SequenceNet  : scores a WHOLE video at once. 1-D conv front end + bidirectional GRU over the
               piece sequence, so the network learns its own temporal context instead of the
               fixed +-2 window. Trained on random 20-minute crops of training videos.

Both expose predict_proba(X) / predict_video(X) and are picklable (weights are moved to CPU
when saving, so a model trained on a GPU box can be used on a CPU laptop by clip.py).
"""
import copy
import math

import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score

from .device import pick_device, amp_dtype


def _t(a, dev):
    return torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)


class _Base:
    def __init__(self, seed=0, device=None):
        self.seed = seed
        self.dev = device or pick_device()
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.history = []
        self.best_epoch = 0

    def _autocast(self):
        dt = amp_dtype(self.dev)
        return torch.autocast(self.dev.type, dtype=dt) if dt is not None else torch.autocast("cpu", enabled=False)

    @property
    def n_weights(self):
        return int(sum(p.numel() for p in self.net.parameters()))

    def __getstate__(self):
        d = self.__dict__.copy()
        d["net"] = {k: v.detach().cpu() for k, v in self.net.state_dict().items()}
        d.pop("dev", None)
        return d

    def __setstate__(self, d):
        state = d.pop("net")
        self.__dict__.update(d)
        self.dev = pick_device()
        self.net = self._build()
        self.net.load_state_dict(state)
        self.net.to(self.dev)


class _ResBlock(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))

    def forward(self, x):
        return x + self.f(x)


class TabularMLP(_Base):
    def __init__(self, n_in, width=256, depth=3, dropout=0.25, lr=2e-3, weight_decay=1e-3, pos_weight=9.0,
                 epochs=120, patience=15, batch_size=512, label_smoothing=0.02, seed=0, device=None):
        super().__init__(seed, device)
        self.n_in, self.width, self.depth, self.dropout = n_in, width, depth, dropout
        self.lr, self.wd, self.pos_weight, self.epochs, self.patience = lr, weight_decay, pos_weight, epochs, patience
        self.batch_size, self.ls = batch_size, label_smoothing
        self.net = self._build().to(self.dev)

    def _build(self):
        torch.manual_seed(self.seed)
        layers = [nn.Linear(self.n_in, self.width), nn.GELU(), nn.Dropout(self.dropout)]
        layers += [_ResBlock(self.width, self.dropout) for _ in range(self.depth - 1)]
        layers += [nn.LayerNorm(self.width), nn.Linear(self.width, 1)]
        return nn.Sequential(*layers)

    def fit(self, X, y, Xv=None, yv=None):
        dev = self.dev
        X, y = _t(X, dev), _t(y, dev)
        if Xv is not None:
            Xv, yv_np = _t(Xv, dev), np.asarray(yv)
        n = len(y)
        steps = math.ceil(n / self.batch_size)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.epochs * steps, pct_start=0.15)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(self.pos_weight, device=dev))
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype(dev) == torch.float16))
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        best, best_ap, wait = copy.deepcopy(self.net.state_dict()), -1.0, 0
        for ep in range(1, self.epochs + 1):
            self.net.train()
            order = torch.randperm(n, generator=gen).to(dev)
            tot = 0.0
            for s in range(0, n, self.batch_size):
                idx = order[s: s + self.batch_size]
                yt = y[idx] * (1 - self.ls) + 0.5 * self.ls
                with self._autocast():
                    out = self.net(X[idx]).squeeze(1)
                loss = loss_fn(out.float(), yt)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += float(loss.detach()) * len(idx)
            rec = {"epoch": ep, "train_loss": tot / n}
            if Xv is not None:
                pv = self._predict_t(Xv)
                rec["val_loss"] = float(loss_fn(torch.logit(torch.as_tensor(pv, device=dev).clamp(1e-6, 1 - 1e-6)),
                                                torch.as_tensor(yv_np, dtype=torch.float32, device=dev)))
                rec["val_pr_auc"] = float(average_precision_score(yv_np, pv))
                if rec["val_pr_auc"] > best_ap + 1e-4:
                    best, best_ap, wait, self.best_epoch = copy.deepcopy(self.net.state_dict()), rec["val_pr_auc"], 0, ep
                else:
                    wait += 1
            self.history.append(rec)
            if Xv is not None and wait >= self.patience:
                break
        if Xv is not None:
            self.net.load_state_dict(best)
        else:
            self.best_epoch = ep
        return self

    @torch.no_grad()
    def _predict_t(self, Xt):
        self.net.eval()
        out = []
        for s in range(0, len(Xt), 8192):
            with self._autocast():
                out.append(torch.sigmoid(self.net(Xt[s: s + 8192]).squeeze(1).float()))
        return torch.cat(out).cpu().numpy().astype(np.float64)

    def predict_proba(self, X):
        p = self._predict_t(_t(X, self.dev))
        return np.column_stack([1 - p, p])


class _SeqNet(nn.Module):
    def __init__(self, n_in, hidden, dropout, kernel=5):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(dropout))
        self.conv = nn.Sequential(nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Sequential(nn.LayerNorm(2 * hidden), nn.Dropout(dropout), nn.Linear(2 * hidden, 1))

    def forward(self, x):                      # x: (B, T, f)
        h = self.inp(x)
        h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        return self.out(h).squeeze(-1)         # (B, T)


class SequenceNet(_Base):
    """Scores a whole video sequence. Input per video: (T, n_in) matrix (no fixed context needed)."""
    def __init__(self, n_in, hidden=96, dropout=0.3, lr=2e-3, weight_decay=1e-3, pos_weight=9.0, epochs=150,
                 patience=20, crop=120, batch_videos=8, seed=0, device=None):
        super().__init__(seed, device)
        self.n_in, self.hidden, self.dropout = n_in, hidden, dropout
        self.lr, self.wd, self.pos_weight, self.epochs, self.patience = lr, weight_decay, pos_weight, epochs, patience
        self.crop, self.batch_videos = crop, batch_videos
        self.net = self._build().to(self.dev)

    def _build(self):
        torch.manual_seed(self.seed)
        return _SeqNet(self.n_in, self.hidden, self.dropout)

    def _batch(self, seqs, rng):
        """Random crops of `crop` pieces, padded to the same length; mask = label >= 0."""
        T = min(self.crop, max(len(y) for _, y in seqs))
        X = np.zeros((len(seqs), T, self.n_in), np.float32)
        Y = np.zeros((len(seqs), T), np.float32)
        M = np.zeros((len(seqs), T), np.float32)
        for i, (x, y) in enumerate(seqs):
            if len(y) > T:
                s = rng.integers(0, len(y) - T + 1)
                x, y = x[s: s + T], y[s: s + T]
            X[i, :len(y)], Y[i, :len(y)] = x, np.clip(y, 0, 1)
            M[i, :len(y)] = (y >= 0)
        return _t(X, self.dev), _t(Y, self.dev), _t(M, self.dev)

    def fit(self, train_seqs, val_seqs=None):
        """train_seqs: list of (X (T, n_in), y (T,) with -1 for ignored pieces)."""
        rng = np.random.default_rng(self.seed)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        pw = torch.tensor(self.pos_weight, device=self.dev)
        best, best_ap, wait = copy.deepcopy(self.net.state_dict()), -1.0, 0
        for ep in range(1, self.epochs + 1):
            self.net.train()
            order = rng.permutation(len(train_seqs))
            tot, cnt = 0.0, 0
            for s in range(0, len(order), self.batch_videos):
                X, Y, M = self._batch([train_seqs[i] for i in order[s: s + self.batch_videos]], rng)
                with self._autocast():
                    out = self.net(X)
                loss = (nn.functional.binary_cross_entropy_with_logits(out.float(), Y, pos_weight=pw, reduction="none") * M).sum() / M.sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
                tot += float(loss.detach()); cnt += 1
            sched.step()
            rec = {"epoch": ep, "train_loss": tot / max(cnt, 1)}
            if val_seqs:
                ps = [self.predict_video(x) for x, _ in val_seqs]
                yv = np.concatenate([y[y >= 0] for _, y in val_seqs])
                pv = np.concatenate([p[y >= 0] for p, (_, y) in zip(ps, val_seqs)])
                rec["val_pr_auc"] = float(average_precision_score(yv, pv))
                rec["val_loss"] = float(nn.functional.binary_cross_entropy(torch.as_tensor(pv).clamp(1e-6, 1 - 1e-6),
                                                                            torch.as_tensor(yv, dtype=torch.float64)))
                if rec["val_pr_auc"] > best_ap + 1e-4:
                    best, best_ap, wait, self.best_epoch = copy.deepcopy(self.net.state_dict()), rec["val_pr_auc"], 0, ep
                else:
                    wait += 1
            self.history.append(rec)
            if val_seqs and wait >= self.patience:
                break
        if val_seqs:
            self.net.load_state_dict(best)
        else:
            self.best_epoch = ep
        return self

    @torch.no_grad()
    def predict_video(self, X):
        self.net.eval()
        with self._autocast():
            out = self.net(_t(X, self.dev)[None])[0].float()
        return torch.sigmoid(out).cpu().numpy().astype(np.float64)
