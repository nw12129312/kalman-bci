#!/usr/bin/env python3
"""Across-day stability of all three decoders: Kalman, Wiener filter, LSTM.

Same design as cross_day.py: train once on the first 70% of the earliest
session (validation 70-80% for LSTM early stopping, day-0 score on the last
20%), then decode every later session three ways, scored on the same bins
(everything after the first `--recal-min` minutes):

  fixed        day-0 decoder unchanged
  re-centered  spikes only, no kinematics: Kalman shifts the baseline column of
               H; Wiener and LSTM replace their input-normalization means with
               the new day's means
  recalibrated uses `--recal-min` minutes of new spikes + kinematics:
               Kalman refits H, Q (keeps A, W); Wiener refits its weights with
               the day-0 history length and ridge; LSTM fine-tunes the day-0
               network (last 25% of the window for early stopping)

Inputs follow run_experiments.py: Kalman uses exp-smoothed raw counts with a
1-bin lag; Wiener and LSTM use square-root counts with their own history.
Hyperparameters are the ones selected on day-0 validation in results.json
(Wiener: 10 bins, ridge 1e4; LSTM: 128 units, 10 bins). The LSTM is trained
with several seeds and the mean (and SD) R² is reported.

Usage:
    python cross_day_models.py data/indy_*.mat [--seeds 0 1 2] [--out results_crossday]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from baselines import LSTMDecoder, WienerFilter, history_matrix, metrics  # noqa: E402
from cross_day import ALPHA, BIN, LAG, recalibrated, recentered, session_date  # noqa: E402
from data import bin_session, chronological_split, load_session, smooth_causal  # noqa: E402
from kalman import KalmanDecoder, make_state  # noqa: E402

W_HIST, W_RIDGE = 10, 1e4
L_HIDDEN, L_SEQ = 128, 10


def r2(V, P):
    return metrics(V, P)["R2_mean"]


def load(path):
    b = bin_session(load_session(path), BIN, units="all", arrays=("M1",))
    return {"counts": b.counts, "X": make_state(b.pos, b.vel), "vel": b.vel, "names": list(b.chan_names),
            "minutes": len(b.counts) * BIN / 60}


def kalman_inputs(counts, X):
    Y = smooth_causal(counts, "exp", alpha=ALPHA)
    return Y[:-LAG], X[LAG:]


def wiener_recentered(wf, Ysq, cal):
    w = copy.copy(wf)
    w.mu = history_matrix(Ysq, wf.n_hist)[cal].mean(0)
    return w


def lstm_recentered(lm, Ysq, cal):
    m = copy.copy(lm)
    m.mu = Ysq[cal].mean(0)
    return m


def lstm_finetune(lm, Ysq, V, cal, lr=1e-3, max_epochs=30, patience=5, seed=0):
    """Fine-tune a copy of the day-0 LSTM on the calibration window (normalization kept)."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    m = copy.copy(lm)
    m.net = copy.deepcopy(lm.net)
    n_tr = int(0.75 * len(cal))
    itr, iva = cal[:n_tr], cal[n_tr:]
    Yn = (Ysq - m.mu) / m.sd
    f = lambda a: torch.tensor(a, dtype=torch.float32)
    Xtr, Xva = f(m._windows(Yn, itr)), f(m._windows(Yn, iva))
    ytr, yva = f((V[itr] - m.vmu) / m.vsd), f((V[iva] - m.vmu) / m.vsd)
    opt = torch.optim.Adam(m.net.parameters(), lr=lr)
    lossf = nn.MSELoss()
    m.net.eval()
    with torch.no_grad():
        best = lossf(m.net(Xva), yva).item()
    best_state, bad = copy.deepcopy(m.net.state_dict()), 0
    for _ in range(max_epochs):
        m.net.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), m.batch_size):
            b = perm[i:i + m.batch_size]
            opt.zero_grad()
            lossf(m.net(Xtr[b]), ytr[b]).backward()
            opt.step()
        m.net.eval()
        with torch.no_grad():
            vl = lossf(m.net(Xva), yva).item()
        if vl < best - 1e-4:
            best, bad, best_state = vl, 0, copy.deepcopy(m.net.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    m.net.load_state_dict(best_state)
    m.net.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--recal-min", type=float, default=2.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results_crossday")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    os.makedirs(a.out, exist_ok=True)
    sessions = sorted(a.sessions, key=lambda p: (session_date(p), p))

    D = {}
    for p in sessions:
        print("loading", os.path.basename(p), flush=True)
        D[p] = load(p)
    shared = [n for n in D[sessions[0]]["names"] if all(n in D[p]["names"] for p in sessions)]

    # ---- day 0 ----
    d = D[sessions[0]]
    C0 = d["counts"][:, [d["names"].index(n) for n in shared]]
    tr, va, te = chronological_split(len(C0))
    keep = C0[tr].mean(0) / BIN >= 0.5
    C0 = C0[:, keep]

    Yk, Xk = kalman_inputs(C0, d["X"])
    trk, _, tek = chronological_split(len(Yk))
    kf = KalmanDecoder().fit(Xk[trk], Yk[trk])
    kmean0 = Yk[trk].mean(0)

    Ysq0, V0 = np.sqrt(C0), d["vel"]
    wf = WienerFilter(W_HIST, W_RIDGE).fit(Ysq0, V0, tr)
    lstms = []
    for s in a.seeds:
        lm = LSTMDecoder(seq_len=L_SEQ, hidden=L_HIDDEN, seed=s).fit(Ysq0, V0, tr, va)
        lstms.append(lm)
        print(f"LSTM seed {s}: {lm.epochs_run} epochs", flush=True)

    day0 = {"kalman": r2(Xk[tek, 2:4], kf.decode(Yk[tek])[:, 2:4]),
            "wiener": r2(V0[te], wf.predict(Ysq0, te)),
            "lstm_each_seed": [r2(V0[te], lm.predict(Ysq0, te)) for lm in lstms]}
    rows = [{"session": os.path.basename(sessions[0]), "days_after_training": 0, "note": "day-0 test split",
             **{f"{m}_{c}": day0[m] for m in ("kalman", "wiener") for c in ("fixed", "recentered", "recalibrated")},
             **{f"lstm_{c}": float(np.mean(day0["lstm_each_seed"])) for c in ("fixed", "recentered", "recalibrated")},
             **{f"lstm_{c}_sd": float(np.std(day0["lstm_each_seed"])) for c in ("fixed", "recentered", "recalibrated")}}]
    print(rows[-1], flush=True)

    n_cal = int(a.recal_min * 60 / BIN)
    for p in sessions[1:]:
        d = D[p]
        C = d["counts"][:, [d["names"].index(n) for n in shared]][:, keep]
        row = {"session": os.path.basename(p), "days_after_training": (session_date(p) - session_date(sessions[0])).days}

        # Kalman (identical to cross_day.py)
        Yk, Xk = kalman_inputs(C, d["X"])
        ev = slice(n_cal, None)
        ks = lambda dec: r2(Xk[ev, 2:4], dec.decode(Yk[ev])[:, 2:4])
        row["kalman_fixed"] = ks(kf)
        row["kalman_recentered"] = ks(recentered(kf, kmean0, Yk[:n_cal].mean(0)))
        row["kalman_recalibrated"] = ks(recalibrated(kf, Xk[:n_cal], Yk[:n_cal]))

        # Wiener and LSTM: same scored window (bins after the calibration block)
        Ysq, V = np.sqrt(C), d["vel"]
        cal, evi = np.arange(n_cal), np.arange(n_cal, len(C) - LAG)
        row["wiener_fixed"] = r2(V[evi], wf.predict(Ysq, evi))
        row["wiener_recentered"] = r2(V[evi], wiener_recentered(wf, Ysq, cal).predict(Ysq, evi))
        row["wiener_recalibrated"] = r2(V[evi], WienerFilter(W_HIST, W_RIDGE).fit(Ysq, V, cal).predict(Ysq, evi))

        res = {"fixed": [], "recentered": [], "recalibrated": []}
        for lm, s in zip(lstms, a.seeds):
            res["fixed"].append(r2(V[evi], lm.predict(Ysq, evi)))
            res["recentered"].append(r2(V[evi], lstm_recentered(lm, Ysq, cal).predict(Ysq, evi)))
            res["recalibrated"].append(r2(V[evi], lstm_finetune(lm, Ysq, V, cal, seed=s).predict(Ysq, evi)))
        for c, v in res.items():
            row[f"lstm_{c}"], row[f"lstm_{c}_sd"] = float(np.mean(v)), float(np.std(v))
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    out = {"trained_on": os.path.basename(sessions[0]), "recal_minutes": a.recal_min, "lstm_seeds": a.seeds,
           "n_channels_used": int(keep.sum()),
           "settings": {"kalman": {"lag_bins": LAG, "exp_alpha": ALPHA, "input": "raw counts"},
                        "wiener": {"history_bins": W_HIST, "ridge": W_RIDGE, "input": "sqrt counts"},
                        "lstm": {"hidden": L_HIDDEN, "seq_len_bins": L_SEQ, "input": "sqrt counts"}},
           "rows": rows}
    with open(os.path.join(a.out, "cross_day_models.json"), "w") as f:
        json.dump(out, f, indent=2)
    write_md(out, os.path.join(a.out, "cross_day_models.md"))
    plot(out, os.path.join(a.out, "fig8_cross_day_models.png"))


NAMES = {"kalman": "Kalman", "wiener": "Wiener", "lstm": "LSTM"}


def write_md(out, path):
    L = [f"# Cross-day decoding, all models (trained on `{out['trained_on']}`)", "",
         f"Velocity R². {out['n_channels_used']} M1 electrodes (multi-unit). Later sessions are scored after the first "
         f"{out['recal_minutes']:g} min (the calibration block). LSTM: mean ± SD over seeds {out['lstm_seeds']}.", ""]
    for c, title in [("fixed", "Fixed day-0 decoder"), ("recentered", "Re-centered (spikes only)"),
                     ("recalibrated", f"Recalibrated ({out['recal_minutes']:g} min)")]:
        L += [f"## {title}", "", "| Session | Days | Kalman | Wiener | LSTM |", "|---|---|---|---|---|"]
        for r in out["rows"]:
            L.append(f"| {r['session'].replace('.mat', '')} | {r['days_after_training']} | {r[f'kalman_{c}']:.3f} | "
                     f"{r[f'wiener_{c}']:.3f} | {r[f'lstm_{c}']:.3f} ± {r[f'lstm_{c}_sd']:.3f} |")
        L.append("")
    with open(path, "w") as f:
        f.write("\n".join(L))


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figures

    rows = out["rows"]
    dx = [r["days_after_training"] for r in rows]
    col = {"kalman": figures.C["kalman"], "wiener": figures.C["wiener"], "lstm": figures.C["lstm"]}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
    for ax, c, title in [(axes[0], "fixed", "Fixed day-0 decoder"),
                         (axes[1], "recalibrated", f"Recalibrated on {out['recal_minutes']:g} min of new data")]:
        ax.axhline(0, color="0.6", lw=0.8)
        for m in ("kalman", "wiener", "lstm"):
            y = np.array([max(r[f"{m}_{c}"], -1.0) for r in rows])
            ax.plot(dx, y, "o-", color=col[m], label=NAMES[m], lw=1.6, ms=4.5)
            if m == "lstm":
                sd = np.array([r[f"lstm_{c}_sd"] for r in rows])
                ax.fill_between(dx, y - sd, y + sd, color=col[m], alpha=0.15, lw=0)
        ax.set_title(title)
        ax.set_xlabel("days after training session")
    lo = min(max(r[f"{m}_{c}"], -1.0) for r in rows for m in NAMES for c in ("fixed", "recalibrated"))
    axes[0].set_ylim(min(-0.1, lo - 0.05), 0.8)
    axes[0].set_ylabel("velocity R²")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.savefig(path, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
