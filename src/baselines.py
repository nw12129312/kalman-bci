"""Comparison decoders (Wiener filter, LSTM; Glaser et al., 2020) and metrics.

Decoders take the full neural series plus the indices to fit or predict, so all
models are scored on the same bins and only use activity up to the current bin."""
import copy

import numpy as np

try:
    import torch  # only needed for the LSTM
except ImportError:
    torch = None


def history_matrix(Y, n_hist):
    "(T, N) -> (T, N*n_hist): bins t, t-1, ..., t-n_hist+1 (zeros before the start)."
    T, N = Y.shape
    out = np.zeros((T, N * n_hist))
    for k in range(n_hist):
        out[k:, k * N:(k + 1) * N] = Y[: T - k]
    return out


class WienerFilter:
    "Ridge regression of velocity on the last n_hist bins of activity."

    def __init__(self, n_hist=5, ridge=1.0):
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
        return np.hstack([Z, np.ones((len(Z), 1))]) @ self.B


class LSTMDecoder:
    "Single-layer LSTM mapping the last seq_len bins of activity to velocity (needs PyTorch)."

    def __init__(self, seq_len=10, hidden=64, dropout=0.25, lr=2e-3, max_epochs=40, patience=5, batch_size=128, seed=0):
        self.seq_len, self.hidden, self.dropout, self.lr = seq_len, hidden, dropout, lr
        self.max_epochs, self.patience, self.batch_size, self.seed = max_epochs, patience, batch_size, seed

    def _windows(self, Y, idx):
        pad = np.vstack([np.zeros((self.seq_len - 1, Y.shape[1])), Y])
        return pad[np.asarray(idx)[:, None] + np.arange(self.seq_len)[None, :]]  # last step = bin idx

    def _train(self, net, Xtr, ytr, Xva, yva, lr, max_epochs, best=np.inf):
        "Adam + MSE with early stopping on the validation loss; returns the best weights."
        opt, lossf = torch.optim.Adam(net.parameters(), lr=lr), torch.nn.MSELoss()
        best_state, bad, epoch = copy.deepcopy(net.state_dict()), 0, 0
        for epoch in range(max_epochs):
            net.train()
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                lossf(net(Xtr[b]), ytr[b]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = lossf(net(Xva), yva).item()
            if vl < best - 1e-4:
                best, bad, best_state = vl, 0, copy.deepcopy(net.state_dict())
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        return net.eval(), epoch + 1

    def _tensors(self, Y, V, itr, iva):
        f = lambda a: torch.tensor(a, dtype=torch.float32)
        Yn = (Y - self.mu) / self.sd
        return (f(self._windows(Yn, itr)), f((V[itr] - self.vmu) / self.vsd),
                f(self._windows(Yn, iva)), f((V[iva] - self.vmu) / self.vsd))

    def fit(self, Y, V, idx_train, idx_val):
        nn = torch.nn
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.mu, self.sd = Y[idx_train].mean(0), Y[idx_train].std(0) + 1e-9
        self.vmu, self.vsd = V[idx_train].mean(0), V[idx_train].std(0) + 1e-9

        class Net(nn.Module):
            def __init__(s, n_in, h, p):
                super().__init__()
                s.lstm, s.drop, s.out = nn.LSTM(n_in, h, batch_first=True), nn.Dropout(p), nn.Linear(h, 2)

            def forward(s, x):
                return s.out(s.drop(s.lstm(x)[0][:, -1]))

        self.net, self.epochs_run = self._train(Net(Y.shape[1], self.hidden, self.dropout),
                                                *self._tensors(Y, V, idx_train, idx_val), self.lr, self.max_epochs)
        return self

    def finetune(self, Y, V, cal, lr=1e-3, max_epochs=30, seed=0):
        "Copy of this decoder fine-tuned on cal (last 25% for early stopping); input normalization kept."
        torch.manual_seed(seed)
        m = copy.copy(self)
        m.net = copy.deepcopy(self.net).eval()
        n_tr = int(0.75 * len(cal))
        Xtr, ytr, Xva, yva = m._tensors(Y, V, cal[:n_tr], cal[n_tr:])
        with torch.no_grad():
            best = torch.nn.MSELoss()(m.net(Xva), yva).item()
        m.net, _ = m._train(m.net, Xtr, ytr, Xva, yva, lr, max_epochs, best)
        return m

    def predict(self, Y, idx):
        X = torch.tensor(self._windows((Y - self.mu) / self.sd, idx), dtype=torch.float32)
        with torch.no_grad():
            return self.net(X).numpy() * self.vsd + self.vmu


def metrics(y, yhat):
    "R², RMSE and correlation per velocity component, and their means."
    r = 1 - ((y - yhat) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    rmse = np.sqrt(((y - yhat) ** 2).mean(0))
    cc = [np.corrcoef(y[:, d], yhat[:, d])[0, 1] for d in range(y.shape[1])]
    return {"R2_x": float(r[0]), "R2_y": float(r[1]), "R2_mean": float(r.mean()),
            "RMSE_x": float(rmse[0]), "RMSE_y": float(rmse[1]),
            "CC_x": float(cc[0]), "CC_y": float(cc[1]), "CC_mean": float(np.mean(cc))}
