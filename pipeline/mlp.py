"""
Our neural network (PyTorch): a Multilayer Perceptron that scores one 10-second piece.

  input (90 or 55 numbers) -> Linear(64) -> ReLU -> Dropout(0.3) -> Linear(32) -> ReLU -> Linear(1) -> sigmoid

Training: weighted binary cross-entropy (highlights count ~9x, because only 10% of pieces are
highlights), Adam optimiser, L2 weight decay, mini-batches of 256 shuffled every epoch.
Early stopping and choosing the best epoch are done in train_compare.py.

The class has the same methods as scikit-learn models (predict_proba), so all models are
compared with exactly the same code.

Run `python mlp.py` for a quick self-test (the loss must go down on a small toy problem).
"""
import copy

import numpy as np
import torch
from torch import nn

torch.set_num_threads(max(1, torch.get_num_threads()))


class MLP:
    def __init__(self, n_in, hidden=(64, 32), dropout=0.3, lr=1e-3, weight_decay=1e-4,
                 pos_weight=9.0, seed=0):
        torch.manual_seed(seed)
        self.gen = torch.Generator().manual_seed(seed)      # for shuffling, so runs are repeatable
        layers, prev = [], n_in
        for i, h in enumerate(hidden):
            layers += [nn.Linear(prev, h), nn.ReLU()]
            if i == 0 and dropout > 0:
                layers.append(nn.Dropout(dropout))           # dropout after the first hidden layer
            prev = h
        layers.append(nn.Linear(prev, 1))                    # output: one raw score (logit)
        self.net = nn.Sequential(*layers)
        self.hidden, self.lr, self.wd, self.pos_weight = hidden, lr, weight_decay, pos_weight
        self._make_training_parts()

    def _make_training_parts(self):
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(self.pos_weight))

    @staticmethod
    def _t(a):
        return torch.as_tensor(np.asarray(a, dtype=np.float32))

    # ---------------------------------------------------------------- training
    def train_epoch(self, X, y, batch_size=256):
        """One pass over all training rows, in a new random order."""
        self.net.train()                                    # dropout ON
        X, y = self._t(X), self._t(y)
        order = torch.randperm(len(y), generator=self.gen)
        for s in range(0, len(y), batch_size):
            idx = order[s: s + batch_size]
            self.opt.zero_grad()
            loss = self.loss_fn(self.net(X[idx]).squeeze(1), y[idx])   # 1. guess, 2. how wrong
            loss.backward()                                             # 3. backpropagation
            self.opt.step()                                             # 4. adjust weights

    @torch.no_grad()
    def loss(self, X, y):
        self.net.eval()
        return float(self.loss_fn(self.net(self._t(X)).squeeze(1), self._t(y)))

    @torch.no_grad()
    def predict_proba(self, X):
        self.net.eval()                                     # dropout OFF
        p = torch.sigmoid(self.net(self._t(X)).squeeze(1)).numpy().astype(np.float64)
        return np.column_stack([1 - p, p])                  # same shape as scikit-learn models

    # ---------------------------------------------------------------- keep the best epoch
    def get_state(self):
        return copy.deepcopy(self.net.state_dict())

    def set_state(self, state):
        self.net.load_state_dict(state)

    @property
    def n_weights(self):
        return int(sum(p.numel() for p in self.net.parameters()))

    # ---------------------------------------------------------------- saving (results/best_model.pkl)
    def __getstate__(self):                                 # don't save the optimiser, only the network
        d = self.__dict__.copy()
        for k in ("opt", "loss_fn", "gen"):
            d.pop(k, None)
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        self.gen = torch.Generator().manual_seed(0)
        self._make_training_parts()


def self_test():
    """Toy problem: label = 1 when two inputs are both high (a pattern a straight line can't learn)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 10)).astype(np.float32)
    y = ((X[:, 0] > 0.8) & (X[:, 1] > 0.8)).astype(np.float32)          # about 4% positives
    net = MLP(10, pos_weight=float((y == 0).sum() / y.sum()), seed=0)
    first = net.loss(X, y)
    for _ in range(30):
        net.train_epoch(X, y)
    last = net.loss(X, y)
    p = net.predict_proba(X)[:, 1]
    ap = np.mean([p[y == 1].mean(), 1 - p[y == 0].mean()])
    return first, last, net.n_weights, ap


if __name__ == "__main__":
    first, last, n, ap = self_test()
    print(f"PyTorch {torch.__version__}: network with {n} weights")
    print(f"self-test: loss {first:.3f} -> {last:.3f}, balanced accuracy {ap:.2f}  "
          f"({'PASS' if last < first * 0.5 and ap > 0.85 else 'FAIL'})")
