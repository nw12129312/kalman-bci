#!/usr/bin/env python3
"""DSCC 275 final project: Kalman filter decoding of reach velocity from motor cortex.

Usage:
    python run_experiments.py data/indy_20160407_02.mat [--out results] [--no-lstm]

Steps (all on M1 channel-level spike counts in 50 ms bins, chronological
70% train / 10% validation / 20% test split):
  1. Descriptive analysis (rates, ACF/PACF, stationarity, neural lead, tuning)
  2. Kalman settings chosen on the VALIDATION set (transform, lag, smoothing,
     noise model, PCA dimension)
  3. Final comparison on the TEST set: Kalman (untuned / tuned / steady-state),
     Wiener filter and LSTM, all scored on identical test bins
  4. Model diagnostics on the tuned Kalman filter's test innovations
  5. Figures + results.json + summary.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from baselines import LSTMDecoder, WienerFilter, metrics  # noqa: E402
from data import (active_channels, bin_session, chronological_split,  # noqa: E402
                  load_session, smooth_causal)
from kalman import KalmanDecoder, make_state  # noqa: E402

BIN = 0.05  # seconds


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def make_features(counts, transform="sqrt", smooth=("none", 3, 0.5)):
    Y = np.sqrt(counts) if transform == "sqrt" else counts.astype(float)
    method, window, alpha = smooth
    return smooth_causal(Y, method, window, alpha)


class PCAProj:
    def __init__(self, k):
        self.k = k

    def fit(self, Y):
        self.mu = Y.mean(0)
        _, _, Vt = np.linalg.svd(Y - self.mu, full_matrices=False)
        self.V = Vt[: self.k].T
        return self

    def __call__(self, Y):
        return (Y - self.mu) @ self.V


def run_kalman(Y, X, lag, fit_idx, eval_idx, diag_Q=False, pca_k=None, innov=False, steady=False):
    """Fit on (Y[t-lag], X[t]) for t in fit_idx; decode the contiguous block eval_idx."""
    fit_idx = fit_idx[fit_idx >= lag]
    Yf, Ye = Y[fit_idx - lag], Y[eval_idx - lag]
    if pca_k:
        p = PCAProj(pca_k).fit(Yf)
        Yf, Ye = p(Yf), p(Ye)
    kf = KalmanDecoder(diag_Q=diag_Q).fit(X[fit_idx], Yf)
    extra = {}
    if steady:
        xs = kf.decode_steady_state(Ye)
    elif innov:
        xs, e, nis, sdiag = kf.decode(Ye, return_innov=True)
        extra = {"innov": e, "nis": nis, "sdiag": sdiag, "N": Ye.shape[1]}
    else:
        xs = kf.decode(Ye)
    m = metrics(X[eval_idx, 2:4], xs[:, 2:4])
    m["ms_per_bin"] = kf.last_decode_seconds_per_bin * 1e3
    return m, xs, kf, extra


def fmt(m):
    return f"R2={m['R2_mean']:.3f}  CC={m['CC_mean']:.3f}"


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-lstm", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    R = {"session": os.path.basename(args.session), "bin_size_s": BIN}

    # ---------------- data ----------------
    sess = load_session(args.session)
    b = bin_session(sess, BIN, units="all", arrays=("M1",))
    T = len(b.counts)
    tr, va, te = chronological_split(T)
    act = active_channels(b.counts[tr], BIN, 0.5)
    X = make_state(b.pos, b.vel)
    speed = np.hypot(*b.vel.T)
    R["data"] = {
        "duration_s": float(T * BIN), "n_bins": T,
        "n_M1_channels": int(b.counts.shape[1]), "n_active_channels": int(act.sum()),
        "dropped_channels_below_0.5Hz": [n for n, a in zip(b.chan_names, act) if not a],
        "n_reaches_target_changes": int(np.any(np.diff(sess["target_pos"], axis=0) != 0, axis=1).sum()),
        "split_bins": {"train": len(tr), "val": len(va), "test": len(te)},
        **b.notes,
    }
    print("data:", {k: v for k, v in R["data"].items() if k != "dropped_channels_below_0.5Hz"})
    counts = b.counts[:, act]

    # ---------------- 1. descriptive ----------------
    from statsmodels.tsa.stattools import acf, adfuller, pacf

    rates = counts[tr].mean(0) / BIN
    desc = {
        "rate_hz_median": float(np.median(rates)), "rate_hz_iqr": [float(x) for x in np.percentile(rates, [25, 75])],
        "speed_mm_s_median": float(np.median(speed)), "speed_mm_s_p95": float(np.percentile(speed, 95)),
    }
    acf_v = {d: acf(b.vel[tr, i], nlags=40) for i, d in enumerate("xy")}
    pacf_v = {d: pacf(b.vel[tr, i], nlags=20) for i, d in enumerate("xy")}
    desc["adf_pvalue_vx"] = float(adfuller(b.vel[tr, 0], maxlag=20)[1])
    desc["adf_pvalue_vy"] = float(adfuller(b.vel[tr, 1], maxlag=20)[1])
    desc["adf_pvalue_px"] = float(adfuller(b.pos[tr, 0], maxlag=20)[1])
    # neural-movement cross-correlation: corr(y_t, speed_{t+k}); k>0 => neural leads
    Z = np.sqrt(counts[tr])
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
    s = (speed[tr] - speed[tr].mean()) / speed[tr].std()
    lags_xc = np.arange(-10, 11)
    xc = []
    for k in lags_xc:
        if k >= 0:
            a_, b_ = Z[: len(s) - k], s[k:]
        else:
            a_, b_ = Z[-k:], s[: len(s) + k]
        xc.append(np.mean(np.abs(a_.T @ b_ / len(b_))))
    xc = np.array(xc)
    desc["neural_lead_ms_peak_xcorr"] = float(lags_xc[np.argmax(xc)] * BIN * 1000)
    R["descriptive"] = desc
    print("descriptive:", desc)

    # ---------------- 2. validation-set selection ----------------
    sel = {}
    log = []

    def val(label, **kw):
        Y = make_features(counts, kw.pop("transform", sel.get("transform", "sqrt")),
                          kw.pop("smooth", sel.get("smooth", ("none", 3, 0.5))))
        m, *_ = run_kalman(Y, X, kw.pop("lag", sel.get("lag", 0)), tr, va,
                           diag_Q=kw.pop("diag_Q", False), pca_k=kw.pop("pca_k", None))
        log.append({"step": label[0], "setting": label[1], **m})
        print(f"  val {label[0]:<10} {label[1]:<14} {fmt(m)}")
        return m["R2_mean"]

    print("validation selection:")
    res = {t: val(("transform", t), transform=t, lag=2) for t in ["raw", "sqrt"]}
    sel["transform"] = max(res, key=res.get)
    lag_grid = list(range(0, 9))
    lag_r2 = [val(("lag", f"{L*50} ms"), lag=L) for L in lag_grid]
    sel["lag"] = lag_grid[int(np.argmax(lag_r2))]
    smooth_opts = {"none": ("none", 3, 0.5), "MA w=2": ("ma", 2, 0), "MA w=3": ("ma", 3, 0),
                   "MA w=5": ("ma", 5, 0), "Exp a=0.3": ("exp", 0, 0.3), "Exp a=0.5": ("exp", 0, 0.5),
                   "Exp a=0.7": ("exp", 0, 0.7)}
    res = {k: val(("smoothing", k), smooth=v) for k, v in smooth_opts.items()}
    best_s = max(res, key=res.get)
    sel["smooth"], sel["smooth_label"] = smooth_opts[best_s], best_s
    res = {"full Q": val(("noise", "full Q")), "diagonal Q": val(("noise", "diagonal Q"), diag_Q=True)}
    sel["diag_Q"] = res["diagonal Q"] > res["full Q"]
    pca_opts = [10, 20, 40, None]
    res = {k: val(("PCA", f"{k} PCs" if k else "none"), pca_k=k, diag_Q=sel["diag_Q"]) for k in pca_opts}
    sel["pca_k"] = max(res, key=res.get)
    R["selected"] = {k: v for k, v in sel.items() if k != "smooth"}
    R["selected"]["lag_ms"] = sel["lag"] * 50
    R["validation_log"] = log
    print("selected:", R["selected"])

    # ---------------- 3. test-set comparison ----------------
    Ysel = make_features(counts, sel["transform"], sel["smooth"])
    Yraw = make_features(counts, "raw")
    Ysq = make_features(counts, "sqrt")
    test, preds = {}, {}

    m, xs, _, _ = run_kalman(Yraw, X, 0, tr, te)
    test["Kalman (untuned: raw counts, no lag)"], preds["kalman_untuned"] = m, xs[:, 2:4]
    m, xs, kf, _ = run_kalman(Ysel, X, sel["lag"], tr, te, diag_Q=sel["diag_Q"], pca_k=sel["pca_k"])
    test["Kalman (tuned)"], preds["kalman"] = m, xs[:, 2:4]
    _, _, _, diag = run_kalman(Ysel, X, sel["lag"], tr, te, diag_Q=sel["diag_Q"], pca_k=sel["pca_k"], innov=True)
    pos_metrics = metrics(X[te, 0:2], xs[:, 0:2])
    m, xs, _, _ = run_kalman(Ysel, X, sel["lag"], tr, te, diag_Q=sel["diag_Q"], pca_k=sel["pca_k"], steady=True)
    test["Kalman (tuned, steady-state gain)"] = m

    # Wiener filter: history length and ridge chosen on validation
    V = b.vel
    best, best_cfg = -np.inf, None
    for h in [1, 3, 5, 10]:
        for lam in [1, 10, 100, 1e3, 1e4, 1e5, 1e6]:
            r = metrics(V[va], WienerFilter(h, lam).fit(Ysq, V, tr).predict(Ysq, va))["R2_mean"]
            if r > best:
                best, best_cfg = r, (h, lam)
    wf = WienerFilter(*best_cfg).fit(Ysq, V, tr)
    p = wf.predict(Ysq, te)
    # real-time latency: one bin at a time (feature row -> prediction)
    from baselines import history_matrix
    Zte = np.hstack([(history_matrix(Ysq, wf.n_hist)[te] - wf.mu) / wf.sd, np.ones((len(te), 1))])
    t0 = time.perf_counter()
    for i in range(300):
        Zte[i] @ wf.B
    test["Wiener filter"] = {**metrics(V[te], p), "ms_per_bin": (time.perf_counter() - t0) / 300 * 1e3}
    preds["wiener"] = p
    R["wiener_selected"] = {"n_hist_bins": best_cfg[0], "ridge": best_cfg[1], "val_R2": float(best)}
    print("wiener selected", R["wiener_selected"])

    if not args.no_lstm:
        import torch

        torch.set_num_threads(max(1, os.cpu_count() or 1))
        best, best_model = -np.inf, None
        for hidden in [64, 128]:
            t0 = time.time()
            lm = LSTMDecoder(seq_len=10, hidden=hidden).fit(Ysq, V, tr, va)
            r = metrics(V[va], lm.predict(Ysq, va))["R2_mean"]
            print(f"  LSTM hidden={hidden}: val R2={r:.3f}, epochs={lm.epochs_run}, {time.time()-t0:.0f}s")
            if r > best:
                best, best_model = r, lm
        p = best_model.predict(Ysq, te)
        # real-time latency: one window at a time through the network
        Wte = torch.tensor(best_model._windows((Ysq - best_model.mu) / best_model.sd, te[:300]),
                           dtype=torch.float32)
        with torch.no_grad():
            t0 = time.perf_counter()
            for i in range(300):
                best_model.net(Wte[i:i + 1])
        test["LSTM"] = {**metrics(V[te], p), "ms_per_bin": (time.perf_counter() - t0) / 300 * 1e3}
        preds["lstm"] = p
        R["lstm_selected"] = {"hidden": best_model.hidden, "seq_len_bins": best_model.seq_len,
                              "epochs": best_model.epochs_run, "val_R2": float(best)}
    R["test"] = test
    R["test_position_metrics_kalman_tuned"] = pos_metrics
    print("test:")
    for k, v in test.items():
        print(f"  {k:<38} {fmt(v)}  {v['ms_per_bin']:.3f} ms/bin")

    # ---------------- 4. diagnostics ----------------
    from scipy import stats
    from statsmodels.stats.diagnostic import acorr_ljungbox

    e, sd = diag["innov"], np.sqrt(diag["sdiag"])
    z = e / sd
    lb_p = np.array([acorr_ljungbox(z[:, j], lags=[10])["lb_pvalue"].iloc[0] for j in range(z.shape[1])])
    err = X[te, 2:4] - preds["kalman"]
    lb_err = acorr_ljungbox(err[:, 0], lags=[10])["lb_pvalue"].iloc[0]
    R["diagnostics"] = {
        "innovations_ljungbox_lag10_frac_p_below_0.05": float((lb_p < 0.05).mean()),
        "innovations_lag1_autocorr_median": float(np.median([np.corrcoef(z[1:, j], z[:-1, j])[0, 1] for j in range(z.shape[1])])),
        "NIS_mean": float(diag["nis"].mean()), "NIS_expected_if_model_correct": int(diag["N"]),
        "standardized_innov_skew_median": float(np.median(stats.skew(z, axis=0))),
        "standardized_innov_excess_kurtosis_median": float(np.median(stats.kurtosis(z, axis=0))),
        "velocity_error_vx_ljungbox_lag10_p": float(lb_err),
        "velocity_error_vx_lag1_autocorr": float(np.corrcoef(err[1:, 0], err[:-1, 0])[0, 1]),
    }
    # same check without input smoothing (smoothing itself adds autocorrelation to y)
    _, _, _, d0 = run_kalman(Yraw, X, sel["lag"], tr, te, innov=True)
    z0 = d0["innov"] / np.sqrt(d0["sdiag"])
    R["diagnostics"]["unsmoothed_innovations_lag1_autocorr_median"] = float(
        np.median([np.corrcoef(z0[1:, j], z0[:-1, j])[0, 1] for j in range(z0.shape[1])]))
    R["diagnostics"]["unsmoothed_innovations_ljungbox_frac_p_below_0.05"] = float(np.mean(
        [acorr_ljungbox(z0[:, j], lags=[10])["lb_pvalue"].iloc[0] < 0.05 for j in range(z0.shape[1])]))
    print("diagnostics:", R["diagnostics"])

    # tuning (linearity check of the observation model) on training data
    L = sel["lag"]
    Ytr = Ysel[tr[tr >= L] - L]
    Vtr = np.hstack([np.ones((len(Ytr), 1)), V[tr[tr >= L]]])
    coef, *_ = np.linalg.lstsq(Vtr, Ytr, rcond=None)
    fit = Vtr @ coef
    tune_r2 = 1 - ((Ytr - fit) ** 2).sum(0) / ((Ytr - Ytr.mean(0)) ** 2).sum(0)
    pd_angle = np.degrees(np.arctan2(coef[2], coef[1]))
    R["descriptive"]["velocity_tuning_R2_median"] = float(np.median(tune_r2))
    R["descriptive"]["velocity_tuning_R2_max"] = float(np.max(tune_r2))

    # ---------------- 5. outputs ----------------
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(R, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    np.savez_compressed(os.path.join(args.out, "test_predictions.npz"), t=b.bin_centers[te],
                        true_vel=V[te], **preds)
    import figures

    figures.make_all(args.out, b=b, te=te, preds=preds, lag_grid=lag_grid, lag_r2=lag_r2,
                     sel=sel, log=log, test=test, acf_v=acf_v, pacf_v=pacf_v, lags_xc=lags_xc, xc=xc,
                     rates=rates, tune_r2=tune_r2, pd_angle=pd_angle, z=z, lb_p=lb_p, err=err)
    figures.write_summary(args.out, R)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
