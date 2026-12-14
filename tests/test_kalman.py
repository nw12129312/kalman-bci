"""Known-answer checks for the Kalman decoder: simulate from a linear-Gaussian
model with known A, H, W, Q, refit, and decode.   Run:  python tests/test_kalman.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kalman import KalmanDecoder  # noqa: E402


def simulate(T=20000, N=60, seed=0):
    rng = np.random.default_rng(seed)
    dt = 0.05
    A = np.eye(5)
    A[0, 2] = A[1, 3] = dt          # position integrates velocity
    A[2, 2] = A[3, 3] = 0.95        # velocity is AR(1)
    W = np.diag([0.5, 0.5, 20.0, 20.0, 0.0])
    W[4, 4] = 1e-12
    H = np.hstack([rng.normal(0, 0.01, (N, 2)), rng.normal(0, 0.05, (N, 2)), rng.uniform(2, 6, (N, 1))])
    Qs = rng.normal(0, 0.3, (N, N))
    Q = Qs @ Qs.T / N + 0.5 * np.eye(N)  # correlated observation noise
    X = np.zeros((T, 5))
    X[0, 4] = 1.0
    for t in range(1, T):
        X[t] = A @ X[t - 1] + rng.multivariate_normal(np.zeros(5), W)
        X[t, 4] = 1.0
    Y = X @ H.T + rng.multivariate_normal(np.zeros(N), Q, size=T)
    return X, Y, A, H, W, Q


def main():
    X, Y, A, H, W, Q = simulate()
    tr, te = slice(0, 15000), slice(15000, None)
    kf = KalmanDecoder().fit(X[tr], Y[tr])
    errA = np.abs(kf.A[:, :4] - A[:, :4]).max()       # dynamics coefficients
    icpt = np.abs(kf.A[2:4, 4]).max() / X[:, 2:4].std()  # velocity intercepts (true 0), in SDs
    errH = np.abs(kf.H - H).max() / np.abs(H).max()
    errQ = np.abs(kf.Q - Q).max() / np.abs(Q).max()
    print(f"max |A_hat - A| (dynamics) = {errA:.4f}   velocity intercept = {icpt:.3f} SD   "
          f"rel. err H = {errH:.4f}   rel. err Q = {errQ:.4f}")
    assert errA < 0.02 and icpt < 0.05 and errH < 0.05 and errQ < 0.1

    xs = kf.decode(Y[te])
    v, vh = X[te, 2:4], xs[:, 2:4]
    r2 = 1 - ((v - vh) ** 2).sum(0) / ((v - v.mean(0)) ** 2).sum(0)
    # an oracle filter with the TRUE parameters is the best achievable linear decoder
    oracle = KalmanDecoder()
    oracle.A, oracle.H, oracle.W, oracle.Q = A, H, W + 1e-12 * np.eye(5), Q
    oracle.x0, oracle.P0 = kf.x0, kf.P0
    xo = oracle.decode(Y[te])[:, 2:4]
    r2o = 1 - ((v - xo) ** 2).sum(0) / ((v - v.mean(0)) ** 2).sum(0)
    print(f"velocity R2: fitted {r2.mean():.3f}  vs oracle (true params) {r2o.mean():.3f}")
    assert r2.mean() > r2o.mean() - 0.02

    xss = kf.decode_steady_state(Y[te])
    # the two filters differ only in the start-up transient, which decays geometrically
    dv = np.abs(xss[-200:, 2:4] - xs[-200:, 2:4]).max() / X[:, 2:4].std()
    print(f"max |full - steady-state| velocity, last 200 bins = {dv:.2e} SD")
    assert dv < 1e-4

    _, _, nis, _ = kf.decode(Y[te], return_innov=True)
    print(f"mean NIS = {nis.mean():.1f} (expected {Y.shape[1]} if the model is right)")
    assert abs(nis.mean() / Y.shape[1] - 1) < 0.1
    print("all checks passed")


if __name__ == "__main__":
    main()
