"""Comparison decoders: Wiener filter and LSTM (as in Glaser et al., 2020).

Both take the FULL neural time series plus the indices of the bins to fit or
predict, so every decoder is scored on exactly the same test bins and only ever
uses activity up to the current bin (causal).
"""
from __future__ import annotations

import time

import numpy as np


def history_matrix(Y: np.ndarray, n_hist: int) -> np.ndarray:
    """(T, N) -> (T, N*n_hist): bins t, t-1, ..., t-n_hist+1 (zeros before the start)."""
    T, N = Y.shape
    out = np.zeros((T, N * n_hist))
    for k in range(n_hist):
        out[k:, k * N:(k + 1) * N] = Y[: T - k]
    return out


class WienerFilter:
    """Ridge regression of velocity on the last n_hist bins of activity."""

    def __init__(self, n_hist: int = 5, ridge: float = 1.0):
        self.n_hist, self.ridge = n_hist, ridge

    def fit(self, Y, V, idx):
        Z = history_matrix(Y, self.n_hist)[idx]
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        Z = np.hstack([(Z - self.mu) / self.sd, np.ones((len(Z), 1))])
        reg = self.ridge * np.eye(Z.shape[1])
        reg[-1, -1] = 0.0
        self.B = np.linalg.solve(Z.T @ Z + reg, Z.T @ V[idx])
        return self

    def predict(self, Y, idx):
        Z = (history_matrix(Y, self.n_hist)[idx] - self.mu) / self.sd
        Z = np.hstack([Z, np.ones((len(Z), 1))])
        t0 = time.perf_counter()
        out = Z @ self.B
        self.last_decode_seconds_per_bin = (time.perf_counter() - t0) / max(len(idx), 1)
        return out


class LSTMDecoder:
    """Single-layer LSTM mapping the last `seq_len` bins of activity to velocity."""

    def __init__(self, seq_len=10, hidden=64, dropout=0.25, lr=2e-3, max_epochs=40,
                 patience=5, batch_size=128, seed=0):
        self.seq_len, self.hidden, self.dropout, self.lr = seq_len, hidden, dropout, lr
        self.max_epochs, self.patience, self.batch_size, self.seed = max_epochs, patience, batch_size, seed

    def _windows(self, Y, idx):
        T, N = Y.shape
        pad = np.vstack([np.zeros((self.seq_len - 1, N)), Y])
        rows = np.asarray(idx)[:, None] + np.arange(self.seq_len)[None, :]
        return pad[rows]  # (len(idx), seq_len, N); last step = bin idx

    def fit(self, Y, V, idx_train, idx_val):
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.mu, self.sd = Y[idx_train].mean(0), Y[idx_train].std(0) + 1e-9
        self.vmu, self.vsd = V[idx_train].mean(0), V[idx_train].std(0) + 1e-9
        Yn = (Y - self.mu) / self.sd
        f = lambda a: torch.tensor(a, dtype=torch.float32)
        Xtr, Xva = f(self._windows(Yn, idx_train)), f(self._windows(Yn, idx_val))
        ytr, yva = f((V[idx_train] - self.vmu) / self.vsd), f((V[idx_val] - self.vmu) / self.vsd)

        class Net(nn.Module):
            def __init__(s, n_in, h, p):
                super().__init__()
                s.lstm = nn.LSTM(n_in, h, batch_first=True)
                s.drop = nn.Dropout(p)
                s.out = nn.Linear(h, 2)

            def forward(s, x):
                o, _ = s.lstm(x)
                return s.out(s.drop(o[:, -1]))

        net = Net(Y.shape[1], self.hidden, self.dropout)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        lossf = nn.MSELoss()
        best, best_state, bad = np.inf, None, 0
        self.history = []
        for epoch in range(self.max_epochs):
            net.train()
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = lossf(net(Xtr[b]), ytr[b])
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = lossf(net(Xva), yva).item()
            self.history.append(vl)
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.net = net.eval()
        self.epochs_run = epoch + 1
        return self

    def predict(self, Y, idx):
        import torch

        X = torch.tensor(self._windows((Y - self.mu) / self.sd, idx), dtype=torch.float32)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.net(X).numpy()
        self.last_decode_seconds_per_bin = (time.perf_counter() - t0) / max(len(idx), 1)
        return out * self.vsd + self.vmu


# ---------------------------------------------------------------------------
def r2(y, yhat):
    """Coefficient of determination per output column."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    ss_res = ((y - yhat) ** 2).sum(0)
    ss_tot = ((y - y.mean(0)) ** 2).sum(0)
    return 1 - ss_res / ss_tot


def metrics(y, yhat) -> dict:
    r = r2(y, yhat)
    rmse = np.sqrt(((y - yhat) ** 2).mean(0))
    cc = [np.corrcoef(y[:, d], yhat[:, d])[0, 1] for d in range(y.shape[1])]
    return {
        "R2_x": float(r[0]), "R2_y": float(r[1]), "R2_mean": float(r.mean()),
        "RMSE_x": float(rmse[0]), "RMSE_y": float(rmse[1]),
        "CC_x": float(cc[0]), "CC_y": float(cc[1]), "CC_mean": float(np.mean(cc)),
    }
