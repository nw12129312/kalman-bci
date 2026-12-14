"""Kalman filter decoder for arm kinematics (after Wu et al., 2006).

State   x_t = [p_x, p_y, v_x, v_y, 1]^T          (cursor position mm, velocity mm/s)
Observ. y_t = binned firing of N channels

    x_t = A x_{t-1} + w_t,   w_t ~ N(0, W)     (movement model)
    y_t = H x_t     + q_t,   q_t ~ N(0, Q)     (neural observation model)

Note on notation: Wu et al. call the process-noise covariance W and the
measurement-noise covariance Q; many textbooks call these Q and R.
"""
from __future__ import annotations

import time

import numpy as np


def make_state(pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """Stack (T,2) position and (T,2) velocity with a constant 1 -> (T,5)."""
    return np.hstack([pos, vel, np.ones((len(pos), 1))])


class KalmanDecoder:
    def __init__(self, ridge: float = 0.0, diag_Q: bool = False):
        self.ridge = ridge      # L2 penalty on H (helps when channels are collinear)
        self.diag_Q = diag_Q    # True -> ignore noise correlations between channels

    # ---- fitting: closed-form least squares (Wu et al. 2006, Appendix A) ----
    def fit(self, X: np.ndarray, Y: np.ndarray) -> "KalmanDecoder":
        """X: (T, d) training states, Y: (T, N) training observations."""
        X1, X2 = X[:-1], X[1:]
        A = np.linalg.solve(X1.T @ X1, X1.T @ X2).T
        A[-1] = 0.0
        A[-1, -1] = 1.0  # the constant stays constant
        Rw = X2 - X1 @ A.T
        W = Rw.T @ Rw / len(Rw)
        W[-1, :] = W[:, -1] = 0.0
        W[-1, -1] = 1e-9  # keep W positive definite

        d = X.shape[1]
        reg = self.ridge * np.eye(d)
        reg[-1, -1] = 0.0  # do not penalise the baseline (intercept) column
        H = np.linalg.solve(X.T @ X + reg, X.T @ Y).T
        Rq = Y - X @ H.T
        Q = Rq.T @ Rq / len(Rq)
        if self.diag_Q:
            Q = np.diag(np.diag(Q))
        Q += 1e-6 * np.eye(len(Q))

        self.A, self.W, self.H, self.Q = A, W, H, Q
        self.x0 = X.mean(axis=0)
        self.P0 = np.cov(X.T) + 1e-9 * np.eye(d)
        return self

    # ---- decoding: predict / update recursion (Wu et al. 2006, Appendix B) ----
    def decode(self, Y: np.ndarray, x0=None, P0=None, return_innov: bool = False):
        A, W, H, Q = self.A, self.W, self.H, self.Q
        x = self.x0.copy() if x0 is None else np.asarray(x0, float).copy()
        P = self.P0.copy() if P0 is None else np.asarray(P0, float).copy()
        d = len(x)
        I = np.eye(d)
        T = len(Y)
        xs = np.empty((T, d))
        innov = np.empty_like(Y, dtype=float) if return_innov else None
        nis = np.empty(T) if return_innov else None  # normalised innovation squared
        sdiag = np.empty_like(Y, dtype=float) if return_innov else None  # predicted innovation variances
        t0 = time.perf_counter()
        for t in range(T):
            # predict
            x = A @ x
            P = A @ P @ A.T + W
            # update
            S = H @ P @ H.T + Q
            e = Y[t] - H @ x
            K = np.linalg.solve(S, H @ P).T          # = P H^T S^-1  (S is symmetric)
            x = x + K @ e
            P = (I - K @ H) @ P
            xs[t] = x
            if return_innov:
                innov[t] = e
                nis[t] = e @ np.linalg.solve(S, e)
                sdiag[t] = np.diag(S)
        self.last_decode_seconds_per_bin = (time.perf_counter() - t0) / max(T, 1)
        if return_innov:
            return xs, innov, nis, sdiag
        return xs

    # ---- steady-state filter: constant gain, much cheaper per bin ----
    def steady_state_gain(self, tol: float = 1e-9, max_iter: int = 5000) -> np.ndarray:
        A, W, H, Q = self.A, self.W, self.H, self.Q
        P = self.P0.copy()
        K_old = None
        for _ in range(max_iter):
            Pp = A @ P @ A.T + W
            S = H @ Pp @ H.T + Q
            K = np.linalg.solve(S, H @ Pp).T
            P = (np.eye(len(P)) - K @ H) @ Pp
            if K_old is not None and np.max(np.abs(K - K_old)) < tol:
                break
            K_old = K
        self.K_ss = K
        return K

    def decode_steady_state(self, Y: np.ndarray, x0=None) -> np.ndarray:
        K = self.K_ss if hasattr(self, "K_ss") else self.steady_state_gain()
        A, H = self.A, self.H
        M = (np.eye(len(A)) - K @ H) @ A  # x_t = M x_{t-1} + K y_t
        x = self.x0.copy() if x0 is None else np.asarray(x0, float).copy()
        xs = np.empty((len(Y), len(x)))
        t0 = time.perf_counter()
        for t in range(len(Y)):
            x = M @ x + K @ Y[t]
            xs[t] = x
        self.last_decode_seconds_per_bin = (time.perf_counter() - t0) / max(len(Y), 1)
        return xs
