#!/usr/bin/env python3
"""DSCC 275 final project: Kalman filter decoding of reach velocity from motor cortex.

Usage:  python run_experiments.py data/indy_20160407_02.mat [--out results] [--no-lstm]

M1 multi-unit spike counts in 50 ms bins, chronological 70/10/20 train/val/test split:
  1. descriptive analysis (rates, ACF/PACF, stationarity, neural lead, tuning)
  2. Kalman settings chosen on the validation set (transform, lag, smoothing, noise model, PCA)
  3. test-set comparison: Kalman (untuned / tuned / steady-state), Wiener filter, LSTM
  4. diagnostics on the tuned Kalman filter's test innovations
  5. figures, results.json and summary.md
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller, pacf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import figures  # noqa: E402
from baselines import LSTMDecoder, WienerFilter, history_matrix, metrics  # noqa: E402
from data import bin_session, chronological_split, load_session, make_features  # noqa: E402
from kalman import KalmanDecoder, make_state  # noqa: E402

BIN = 0.05  # seconds


fmt = lambda m: f"R2={m['R2_mean']:.3f}  CC={m['CC_mean']:.3f}"


class PCAProj:
    def __init__(self, k):
        self.k = k

    def fit(self, Y):
        self.mu = Y.mean(0)
        self.V = np.linalg.svd(Y - self.mu, full_matrices=False)[2][: self.k].T
        return self

    def __call__(self, Y):
        return (Y - self.mu) @ self.V


def run_kalman(Y, X, lag, fit_idx, eval_idx, diag_Q=False, pca_k=None, innov=False, steady=False):
    "Fit on (Y[t-lag], X[t]) for t in fit_idx; decode the contiguous block eval_idx."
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-lstm", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---- data: 50 ms bins, drop channels below 0.5 Hz in the training data ----
    sess = load_session(args.session)
    b = bin_session(sess, BIN)
    tr, va, te = chronological_split(len(b.counts))
    act = b.counts[tr].mean(0) / BIN >= 0.5
    counts, X, V = b.counts[:, act], make_state(b.pos, b.vel), b.vel
    speed = np.hypot(*V.T)
    R = {"session": os.path.basename(args.session), "bin_size_s": BIN, "data": {
        "duration_s": float(len(b.counts) * BIN), "n_bins": len(b.counts),
        "n_M1_channels": int(b.counts.shape[1]), "n_active_channels": int(act.sum()),
        "dropped_channels_below_0.5Hz": [n for n, a in zip(b.chan_names, act) if not a],
        "n_reaches_target_changes": int(np.any(np.diff(sess["target_pos"], axis=0) != 0, axis=1).sum()),
        "split_bins": {"train": len(tr), "val": len(va), "test": len(te)}, **b.notes}}

    # ---- 1. descriptive analysis ----
    rates = counts[tr].mean(0) / BIN
    acf_v = {d: acf(V[tr, i], nlags=40) for i, d in enumerate("xy")}
    pacf_v = {d: pacf(V[tr, i], nlags=20) for i, d in enumerate("xy")}
    # mean |corr(y_t, speed_{t+k})| over channels; k > 0 means neural activity leads
    Z = np.sqrt(counts[tr])
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
    s = (speed[tr] - speed[tr].mean()) / speed[tr].std()
    lags_xc = np.arange(-10, 11)
    xc = np.array([np.mean(np.abs((Z[:len(s) - k].T @ s[k:]) / (len(s) - k))) if k >= 0 else
                   np.mean(np.abs((Z[-k:].T @ s[:len(s) + k]) / (len(s) + k))) for k in lags_xc])
    R["descriptive"] = {
        "rate_hz_median": float(np.median(rates)), "rate_hz_iqr": [float(x) for x in np.percentile(rates, [25, 75])],
        "speed_mm_s_median": float(np.median(speed)), "speed_mm_s_p95": float(np.percentile(speed, 95)),
        "adf_pvalue_vx": float(adfuller(V[tr, 0], maxlag=20)[1]),
        "adf_pvalue_vy": float(adfuller(V[tr, 1], maxlag=20)[1]),
        "adf_pvalue_px": float(adfuller(b.pos[tr, 0], maxlag=20)[1]),
        "neural_lead_ms_peak_xcorr": float(lags_xc[np.argmax(xc)] * BIN * 1000)}

    # ---- 2. Kalman settings, chosen one after another on the validation set ----
    sel, log = {"transform": "sqrt", "lag": 0, "smooth": ("none", 3, 0.5)}, []

    def val(step, setting, **kw):
        """Validation R² with the current selection, overridden by kw."""
        c = {**sel, "diag_Q": False, "pca_k": None, **kw}
        m, *_ = run_kalman(make_features(counts, c["transform"], c["smooth"]), X, c["lag"], tr, va,
                           diag_Q=c["diag_Q"], pca_k=c["pca_k"])
        log.append({"step": step, "setting": setting, **m})
        print(f"  val {step:<10} {setting:<14} {fmt(m)}")
        return m["R2_mean"]

    best = lambda res: max(res, key=res.get)
    sel["transform"] = best({t: val("transform", t, transform=t, lag=2) for t in ["raw", "sqrt"]})
    lag_grid = list(range(9))
    lag_r2 = [val("lag", f"{L*50} ms", lag=L) for L in lag_grid]
    sel["lag"] = lag_grid[int(np.argmax(lag_r2))]
    smooth_opts = {"none": ("none", 3, 0.5), "MA w=2": ("ma", 2, 0), "MA w=3": ("ma", 3, 0), "MA w=5": ("ma", 5, 0),
                   "Exp a=0.3": ("exp", 0, 0.3), "Exp a=0.5": ("exp", 0, 0.5), "Exp a=0.7": ("exp", 0, 0.7)}
    sel["smooth_label"] = best({k: val("smoothing", k, smooth=v) for k, v in smooth_opts.items()})
    sel["smooth"] = smooth_opts[sel["smooth_label"]]
    full_q = val("noise", "full Q")
    sel["diag_Q"] = val("noise", "diagonal Q", diag_Q=True) > full_q
    sel["pca_k"] = best({k: val("PCA", f"{k} PCs" if k else "none", pca_k=k, diag_Q=sel["diag_Q"])
                         for k in [10, 20, 40, None]})
    R["selected"] = {"transform": sel["transform"], "lag": sel["lag"], "smooth_label": sel["smooth_label"],
                     "diag_Q": sel["diag_Q"], "pca_k": sel["pca_k"], "lag_ms": sel["lag"] * 50}
    R["validation_log"] = log
    print("selected:", R["selected"])

    # ---- 3. test-set comparison (identical test bins for every model) ----
    Ysel = make_features(counts, sel["transform"], sel["smooth"])
    Yraw, Ysq = make_features(counts, "raw"), make_features(counts, "sqrt")
    tuned = dict(diag_Q=sel["diag_Q"], pca_k=sel["pca_k"])
    test, preds = {}, {}
    m, xs, _, _ = run_kalman(Yraw, X, 0, tr, te)
    test["Kalman (untuned: raw counts, no lag)"], preds["kalman_untuned"] = m, xs[:, 2:4]
    m, xs, _, _ = run_kalman(Ysel, X, sel["lag"], tr, te, **tuned)
    test["Kalman (tuned)"], preds["kalman"] = m, xs[:, 2:4]
    pos_metrics = metrics(X[te, 0:2], xs[:, 0:2])
    diag = run_kalman(Ysel, X, sel["lag"], tr, te, innov=True, **tuned)[3]
    test["Kalman (tuned, steady-state gain)"] = run_kalman(Ysel, X, sel["lag"], tr, te, steady=True, **tuned)[0]

    # Wiener filter: history length and ridge chosen on validation
    cfgs = [(h, lam) for h in [1, 3, 5, 10] for lam in [1, 10, 100, 1e3, 1e4, 1e5, 1e6]]
    val_r2 = [metrics(V[va], WienerFilter(h, lam).fit(Ysq, V, tr).predict(Ysq, va))["R2_mean"] for h, lam in cfgs]
    wf = WienerFilter(*cfgs[int(np.argmax(val_r2))]).fit(Ysq, V, tr)
    preds["wiener"] = wf.predict(Ysq, te)
    Zte = np.hstack([(history_matrix(Ysq, wf.n_hist)[te] - wf.mu) / wf.sd, np.ones((len(te), 1))])
    t0 = time.perf_counter()
    for i in range(300):  # real-time latency: one bin at a time
        Zte[i] @ wf.B
    test["Wiener filter"] = {**metrics(V[te], preds["wiener"]), "ms_per_bin": (time.perf_counter() - t0) / 300 * 1e3}
    R["wiener_selected"] = {"n_hist_bins": wf.n_hist, "ridge": wf.ridge, "val_R2": float(max(val_r2))}

    # LSTM over the last 10 bins; hidden size chosen on validation
    if not args.no_lstm:
        import torch
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        lstms = [LSTMDecoder(seq_len=10, hidden=h).fit(Ysq, V, tr, va) for h in [64, 128]]
        lstm_val = [metrics(V[va], lm.predict(Ysq, va))["R2_mean"] for lm in lstms]
        lm = lstms[int(np.argmax(lstm_val))]
        preds["lstm"] = lm.predict(Ysq, te)
        Wte = torch.tensor(lm._windows((Ysq - lm.mu) / lm.sd, te[:300]), dtype=torch.float32)
        with torch.no_grad():
            t0 = time.perf_counter()
            for i in range(300):  # real-time latency: one window at a time
                lm.net(Wte[i:i + 1])
        test["LSTM"] = {**metrics(V[te], preds["lstm"]), "ms_per_bin": (time.perf_counter() - t0) / 300 * 1e3}
        R["lstm_selected"] = {"hidden": lm.hidden, "seq_len_bins": lm.seq_len, "epochs": lm.epochs_run,
                              "val_R2": float(max(lstm_val))}
    R["test"], R["test_position_metrics_kalman_tuned"] = test, pos_metrics
    for k, v in test.items():
        print(f"  {k:<38} {fmt(v)}  {v['ms_per_bin']:.3f} ms/bin")

    # ---- 4. diagnostics: whiteness, Gaussianity and NIS of the standardized innovations ----
    lb = lambda x: acorr_ljungbox(x, lags=[10])["lb_pvalue"].iloc[0]
    lag1 = lambda x: np.corrcoef(x[1:], x[:-1])[0, 1]
    z = diag["innov"] / np.sqrt(diag["sdiag"])
    lb_p = np.array([lb(c) for c in z.T])
    err = X[te, 2:4] - preds["kalman"]
    # same check without input smoothing (smoothing itself adds autocorrelation)
    d0 = run_kalman(Yraw, X, sel["lag"], tr, te, innov=True)[3]
    z0 = d0["innov"] / np.sqrt(d0["sdiag"])
    R["diagnostics"] = {
        "innovations_ljungbox_lag10_frac_p_below_0.05": float((lb_p < 0.05).mean()),
        "innovations_lag1_autocorr_median": float(np.median([lag1(c) for c in z.T])),
        "NIS_mean": float(diag["nis"].mean()), "NIS_expected_if_model_correct": int(diag["N"]),
        "standardized_innov_skew_median": float(np.median(stats.skew(z, axis=0))),
        "standardized_innov_excess_kurtosis_median": float(np.median(stats.kurtosis(z, axis=0))),
        "velocity_error_vx_ljungbox_lag10_p": float(lb(err[:, 0])),
        "velocity_error_vx_lag1_autocorr": float(lag1(err[:, 0])),
        "unsmoothed_innovations_lag1_autocorr_median": float(np.median([lag1(c) for c in z0.T])),
        "unsmoothed_innovations_ljungbox_frac_p_below_0.05": float(np.mean([lb(c) < 0.05 for c in z0.T]))}
    print("diagnostics:", R["diagnostics"])

    # linear velocity tuning of single channels (the observation model, one channel at a time)
    L = sel["lag"]
    Ytr = Ysel[tr[tr >= L] - L]
    Vtr = np.hstack([np.ones((len(Ytr), 1)), V[tr[tr >= L]]])
    coef = np.linalg.lstsq(Vtr, Ytr, rcond=None)[0]
    tune_r2 = 1 - ((Ytr - Vtr @ coef) ** 2).sum(0) / ((Ytr - Ytr.mean(0)) ** 2).sum(0)
    pd_angle = np.degrees(np.arctan2(coef[2], coef[1]))
    R["descriptive"]["velocity_tuning_R2_median"] = float(np.median(tune_r2))
    R["descriptive"]["velocity_tuning_R2_max"] = float(np.max(tune_r2))

    # ---- 5. outputs ----
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(R, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    np.savez_compressed(os.path.join(args.out, "test_predictions.npz"), t=b.bin_centers[te], true_vel=V[te], **preds)
    figures.make_all(args.out, b=b, te=te, preds=preds, lag_grid=lag_grid, lag_r2=lag_r2, sel=sel, log=log,
                     test=test, acf_v=acf_v, pacf_v=pacf_v, lags_xc=lags_xc, xc=xc, rates=rates, tune_r2=tune_r2,
                     pd_angle=pd_angle, z=z, lb_p=lb_p, err=err)
    figures.write_summary(args.out, R)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
