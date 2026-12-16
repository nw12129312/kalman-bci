#!/usr/bin/env python3
"""Across-day stability of all three decoders: Kalman, Wiener filter, LSTM.

Same design as cross_day.py (train on day 0, score every later session after the
first --recal-min minutes), with three conditions per decoder:
  fixed        day-0 decoder unchanged
  re-centered  spikes only: Kalman shifts the baseline column of H; Wiener and LSTM
               replace their input-normalization means with the new day's means
  recalibrated --recal-min minutes of spikes + kinematics: Kalman refits H, Q (keeps
               A, W); Wiener refits its weights; the LSTM fine-tunes the day-0 network
Kalman uses exp-smoothed raw counts with a 1-bin lag; Wiener and LSTM use square-root
counts. Hyperparameters are the day-0 validation choices from run_experiments.py
(Wiener: 10 bins, ridge 1e4; LSTM: 128 units, 10 bins). LSTM R² is the mean (SD) over seeds.

Usage:  python cross_day_models.py data/indy_*.mat [--seeds 0 1 2] [--out results_crossday]
"""
import argparse
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from baselines import LSTMDecoder, WienerFilter, history_matrix, metrics  # noqa: E402
from cross_day import ALPHA, BIN, LAG, kalman_inputs, load_sessions, recalibrated, recentered, session_date  # noqa: E402
from data import chronological_split  # noqa: E402
from kalman import KalmanDecoder, make_state  # noqa: E402

W_HIST, W_RIDGE = 10, 1e4
L_HIDDEN, L_SEQ = 128, 10
CONDS = ("fixed", "recentered", "recalibrated")
r2 = lambda V, P: metrics(V, P)["R2_mean"]


def wiener_recentered(wf, Ysq, cal):
    w = copy.copy(wf)
    w.mu = history_matrix(Ysq, wf.n_hist)[cal].mean(0)
    return w


def lstm_recentered(lm, Ysq, cal):
    m = copy.copy(lm)
    m.mu = Ysq[cal].mean(0)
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
    sessions, D, _, idx = load_sessions(a.sessions)
    C = {p: D[p].counts[:, ix] for p, ix in idx.items()}

    # ---- day 0: train every decoder on the first 70% (LSTM early-stops on 70-80%) ----
    p0 = sessions[0]
    tr, va, te = chronological_split(len(C[p0]))
    keep = C[p0][tr].mean(0) / BIN >= 0.5  # electrodes active on day 0
    C = {p: c[:, keep] for p, c in C.items()}
    Yk, Xk = kalman_inputs(C[p0], make_state(D[p0].pos, D[p0].vel))
    trk, _, tek = chronological_split(len(Yk))
    kf = KalmanDecoder().fit(Xk[trk], Yk[trk])
    kmean0 = Yk[trk].mean(0)
    Ysq0, V0 = np.sqrt(C[p0]), D[p0].vel
    wf = WienerFilter(W_HIST, W_RIDGE).fit(Ysq0, V0, tr)
    lstms = [LSTMDecoder(seq_len=L_SEQ, hidden=L_HIDDEN, seed=s).fit(Ysq0, V0, tr, va) for s in a.seeds]
    k0, w0 = r2(Xk[tek, 2:4], kf.decode(Yk[tek])[:, 2:4]), r2(V0[te], wf.predict(Ysq0, te))
    l0 = [r2(V0[te], lm.predict(Ysq0, te)) for lm in lstms]
    rows = [{"session": os.path.basename(p0), "days_after_training": 0, "note": "day-0 test split",
             **{f"{m}_{c}": v for m, v in (("kalman", k0), ("wiener", w0)) for c in CONDS},
             **{f"lstm_{c}": float(np.mean(l0)) for c in CONDS}, **{f"lstm_{c}_sd": float(np.std(l0)) for c in CONDS}}]

    # ---- later sessions: score everything after the calibration block ----
    n_cal = int(a.recal_min * 60 / BIN)
    for p in sessions[1:]:
        row = {"session": os.path.basename(p), "days_after_training": (session_date(p) - session_date(p0)).days}
        Yk, Xk = kalman_inputs(C[p], make_state(D[p].pos, D[p].vel))
        ks = lambda dec: r2(Xk[n_cal:, 2:4], dec.decode(Yk[n_cal:])[:, 2:4])
        row["kalman_fixed"] = ks(kf)
        row["kalman_recentered"] = ks(recentered(kf, kmean0, Yk[:n_cal].mean(0)))
        row["kalman_recalibrated"] = ks(recalibrated(kf, Xk[:n_cal], Yk[:n_cal]))

        Ysq, V = np.sqrt(C[p]), D[p].vel
        cal, evi = np.arange(n_cal), np.arange(n_cal, len(Ysq) - LAG)
        row["wiener_fixed"] = r2(V[evi], wf.predict(Ysq, evi))
        row["wiener_recentered"] = r2(V[evi], wiener_recentered(wf, Ysq, cal).predict(Ysq, evi))
        row["wiener_recalibrated"] = r2(V[evi], WienerFilter(W_HIST, W_RIDGE).fit(Ysq, V, cal).predict(Ysq, evi))
        res = {c: [] for c in CONDS}
        for lm, s in zip(lstms, a.seeds):
            res["fixed"].append(r2(V[evi], lm.predict(Ysq, evi)))
            res["recentered"].append(r2(V[evi], lstm_recentered(lm, Ysq, cal).predict(Ysq, evi)))
            res["recalibrated"].append(r2(V[evi], lm.finetune(Ysq, V, cal, seed=s).predict(Ysq, evi)))
        for c, v in res.items():
            row[f"lstm_{c}"], row[f"lstm_{c}_sd"] = float(np.mean(v)), float(np.std(v))
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    out = {"trained_on": os.path.basename(p0), "recal_minutes": a.recal_min, "lstm_seeds": a.seeds,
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
    from figures import COLORS

    rows = out["rows"]
    dx = [r["days_after_training"] for r in rows]
    col = {"kalman": COLORS["kalman"], "wiener": COLORS["wiener"], "lstm": COLORS["lstm"]}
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
    plt.close(fig)


if __name__ == "__main__":
    main()
