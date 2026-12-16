"""Kalman filter decoder for cursor kinematics (Wu et al., 2006).

Notation follows Wu et al.: W is the process-noise and Q the measurement-noise covariance."""
import time

import numpy as np


def make_state(pos, vel):
    "State x_t = [px, py, vx, vy, 1]."
    return np.hstack([pos, vel, np.ones((len(pos), 1))])


class KalmanDecoder:
    """Kalman filter decoder (Wu et al., 2006).

    x_t = A x_{t-1} + w_t, w ~ N(0, W)   movement model
    y_t = H x_t + q_t,     q ~ N(0, Q)   neural observation model
    """

    def __init__(self, diag_Q=False):
        self.diag_Q = diag_Q  # True ignores noise correlations between channels

    def fit(self, X, Y):
        "Closed-form least squares on training states X (T, 5) and observations Y (T, N)."
        X1, X2 = X[:-1], X[1:]
        A = np.linalg.solve(X1.T @ X1, X1.T @ X2).T
        A[-1] = 0.0
        A[-1, -1] = 1.0  # the constant stays constant
        Rw = X2 - X1 @ A.T
        W = Rw.T @ Rw / len(Rw)
        W[-1, :] = W[:, -1] = 0.0
        W[-1, -1] = 1e-9  # keep W positive definite
        H = np.linalg.solve(X.T @ X, X.T @ Y).T
        Rq = Y - X @ H.T
        Q = Rq.T @ Rq / len(Rq)
        if self.diag_Q:
            Q = np.diag(np.diag(Q))
        Q += 1e-6 * np.eye(len(Q))
        self.A, self.W, self.H, self.Q = A, W, H, Q
        self.x0, self.P0 = X.mean(axis=0), np.cov(X.T) + 1e-9 * np.eye(X.shape[1])
        return self

    def decode(self, Y, return_innov=False):
        "Predict/update recursion; optionally also innovations, NIS and innovation variances."
        A, W, H, Q = self.A, self.W, self.H, self.Q
        x, P, I = self.x0.copy(), self.P0.copy(), np.eye(len(self.x0))
        xs, innov, nis, sdiag = np.empty((len(Y), len(x))), np.empty_like(Y, dtype=float), np.empty(len(Y)), np.empty_like(Y, dtype=float)
        t0 = time.perf_counter()
        for t in range(len(Y)):
            x, P = A @ x, A @ P @ A.T + W              # predict
            S = H @ P @ H.T + Q
            e = Y[t] - H @ x
            K = np.linalg.solve(S, H @ P).T            # = P H^T S^-1
            x, P = x + K @ e, (I - K @ H) @ P          # update
            xs[t] = x
            if return_innov:
                innov[t], nis[t], sdiag[t] = e, e @ np.linalg.solve(S, e), np.diag(S)
        self.last_decode_seconds_per_bin = (time.perf_counter() - t0) / max(len(Y), 1)
        return (xs, innov, nis, sdiag) if return_innov else xs

    def decode_steady_state(self, Y, tol=1e-9, max_iter=5000):
        "Constant-gain filter: iterate the Riccati recursion to convergence, then x_t = M x_{t-1} + K y_t."
        A, W, H, Q = self.A, self.W, self.H, self.Q
        P, K_old = self.P0.copy(), None
        for _ in range(max_iter):
            Pp = A @ P @ A.T + W
            K = np.linalg.solve(H @ Pp @ H.T + Q, H @ Pp).T
            P = (np.eye(len(P)) - K @ H) @ Pp
            if K_old is not None and np.max(np.abs(K - K_old)) < tol:
                break
            K_old = K
        M = (np.eye(len(A)) - K @ H) @ A
        x, xs = self.x0.copy(), np.empty((len(Y), len(A)))
        t0 = time.perf_counter()
        for t in range(len(Y)):
            x = M @ x + K @ Y[t]
            xs[t] = x
        self.last_decode_seconds_per_bin = (time.perf_counter() - t0) / max(len(Y), 1)
        return xs
