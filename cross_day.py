#!/usr/bin/env python3
"""Across-day stability of the Kalman decoder (proposal question 3).

Train once on the first (earliest) session, then decode every later session
three ways, all scored on the same bins:

  * fixed        - the day-0 decoder, unchanged
  * re-centered  - day-0 decoder, but each channel's baseline (the intercept
                   column of H) is shifted by how much its mean firing rate
                   changed. Uses only the first `--recal-min` minutes of
                   spikes, no kinematics (unsupervised).
  * recalibrated - keep A and W (movement model) but refit H and Q (neural
                   model) on the first `--recal-min` minutes of the new day,
                   with kinematics (supervised, like a short calibration block)

The calibration window (the longest one in --sweep) is excluded from scoring
for every method. Day 0 is scored on its own last 20% (the same test split as
run_experiments.py).

Channels: all units on an electrode are summed (multi-unit threshold
crossings), because sorted units are not matched across days but electrodes
are. Only M1 electrodes present in every session are used, and of those only
the ones firing >= 0.5 Hz in the day-0 training data.

Usage:
    python cross_day.py data/indy_20160407_02.mat data/indy_*.mat [--out results_crossday]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import date

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from baselines import metrics  # noqa: E402
from data import bin_session, chronological_split, load_session, smooth_causal  # noqa: E402
from kalman import KalmanDecoder, make_state  # noqa: E402

BIN, LAG, ALPHA = 0.05, 1, 0.7  # settings selected on day 0's validation set


def session_date(path):
    m = re.search(r"(\d{8})", os.path.basename(path))
    return date(int(m[1][:4]), int(m[1][4:6]), int(m[1][6:]))


def prep(path):
    """Binned, smoothed counts (T, N), aligned states (T, 5), channel names, minutes."""
    b = bin_session(load_session(path), BIN, units="all", arrays=("M1",))
    Y = smooth_causal(b.counts, "exp", alpha=ALPHA)
    X = make_state(b.pos, b.vel)
    return Y[:-LAG], X[LAG:], list(b.chan_names), len(b.counts) * BIN / 60


def recentered(kf, mean_old, mean_new):
    """Copy of kf with each channel's baseline shifted by its change in mean rate."""
    rc = KalmanDecoder()
    rc.__dict__.update({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in kf.__dict__.items()})
    rc.H[:, -1] += mean_new - mean_old
    return rc


def recalibrated(kf, Xc, Yc):
    """Refit H, Q on calibration data; keep the day-0 movement model."""
    rc = KalmanDecoder().fit(Xc, Yc)
    rc.A, rc.W = kf.A, kf.W
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--recal-min", type=float, default=2.0)
    ap.add_argument("--sweep", type=float, nargs="*", default=[0.5, 1, 2],
                    help="also report recalibrated R² for these calibration lengths (min)")
    ap.add_argument("--out", default="results_crossday")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sessions = sorted(a.sessions, key=lambda p: (session_date(p), p))

    data = {}
    for p in sessions:
        print("loading", os.path.basename(p), flush=True)
        data[p] = prep(p)

    # Channels shared by every session, in day-0 order.
    shared = [n for n in data[sessions[0]][2] if all(n in data[p][2] for p in sessions)]
    print(f"{len(shared)} M1 electrodes shared by all {len(sessions)} sessions")

    def cols(p):
        Y, X, names, mins = data[p]
        return Y[:, [names.index(n) for n in shared]], X, mins

    # ---- day 0: train on first 70%, score on last 20% ----
    Y0, X0, mins0 = cols(sessions[0])
    tr, _, te = chronological_split(len(Y0))
    keep = Y0[tr].mean(0) / BIN >= 0.5
    chans = [n for n, k in zip(shared, keep) if k]
    kf = KalmanDecoder().fit(X0[tr], Y0[tr][:, keep])
    mean0 = Y0[tr][:, keep].mean(0)
    m0 = metrics(X0[te, 2:4], kf.decode(Y0[te][:, keep])[:, 2:4])["R2_mean"]
    d0 = session_date(sessions[0])
    rows = [{"session": os.path.basename(sessions[0]), "days_after_training": 0, "minutes": round(mins0, 1),
             "R2_fixed": m0, "R2_recentered": m0, "R2_recalibrated": m0, "note": "day-0 held-out test split"}]
    print(rows[-1])

    for p in sessions[1:]:
        Y, X, mins = cols(p)
        Y = Y[:, keep]
        n_cal = int(a.recal_min * 60 / BIN)
        n_max = int(max([a.recal_min] + a.sweep) * 60 / BIN)
        ev = slice(n_max, None)   # same scored bins for every method and calibration length
        score = lambda dec: metrics(X[ev, 2:4], dec.decode(Y[ev])[:, 2:4])["R2_mean"]
        row = {"session": os.path.basename(p), "days_after_training": (session_date(p) - d0).days,
               "minutes": round(mins, 1),
               "R2_fixed": score(kf),
               "R2_recentered": score(recentered(kf, mean0, Y[:n_cal].mean(0))),
               "R2_recalibrated": score(recalibrated(kf, X[:n_cal], Y[:n_cal])),
               "mean_abs_rate_change_hz": float(np.abs(Y[:n_cal].mean(0) - mean0).mean() / BIN)}
        for s in a.sweep:
            k = int(s * 60 / BIN)
            row[f"R2_recalibrated_{s:g}min"] = score(recalibrated(kf, X[:k], Y[:k]))
        rows.append(row)
        print(row, flush=True)

    out = {"trained_on": os.path.basename(sessions[0]), "recal_minutes": a.recal_min,
           "n_shared_m1_electrodes": len(shared), "n_channels_used": len(chans), "channels_used": chans,
           "settings": {"bin_s": BIN, "lag_bins": LAG, "exp_smoothing_alpha": ALPHA, "units": "all (multi-unit)"},
           "rows": rows}
    with open(os.path.join(a.out, "cross_day.json"), "w") as f:
        json.dump(out, f, indent=2)
    write_md(out, os.path.join(a.out, "cross_day.md"), a.sweep)
    plot(out, os.path.join(a.out, "fig7_cross_day.png"))


def write_md(out, path, sweep):
    lines = [f"# Cross-day decoding (trained on `{out['trained_on']}`)", "",
             f"{out['n_channels_used']} M1 electrodes (multi-unit), shared by all sessions and active on day 0. "
             f"Calibration window: first {out['recal_minutes']:g} min of each later session, not scored.", "",
             "| Session | Days | Fixed R² | Re-centered R² | Recalibrated R² | "
             + " | ".join(f"Recal {s:g} min" for s in sweep) + " |",
             "|---|---|---|---|---|" + "---|" * len(sweep)]
    for r in out["rows"]:
        extra = " | ".join(f"{r.get(f'R2_recalibrated_{s:g}min', float('nan')):.3f}" for s in sweep)
        lines.append(f"| {r['session'].replace('.mat', '')} | {r['days_after_training']} | {r['R2_fixed']:.3f} | "
                     f"{r['R2_recentered']:.3f} | {r['R2_recalibrated']:.3f} | {extra} |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figures

    rows = out["rows"]
    dx = [r["days_after_training"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.axhline(0, color="0.6", lw=0.8)
    series = [("R2_fixed", "day-0 decoder, fixed", figures.C["kalman_untuned"], "o"),
              ("R2_recentered", "re-centered baselines (spikes only)", figures.C["wiener"], "s"),
              ("R2_recalibrated", f"recalibrated H, Q ({out['recal_minutes']:g} min)", figures.C["kalman"], "D")]
    for key, lab, col, mk in series:
        ax.plot(dx, [max(r[key], -1.0) for r in rows], marker=mk, color=col, label=lab, lw=1.6, ms=5)
    lo = min(max(r[k], -1.0) for r in rows for k, *_ in series)
    ax.set_ylim(min(-0.1, lo - 0.05), 0.65)
    ax.set_xlabel("days after training session")
    ax.set_ylabel("velocity R²")
    ax.set_title("Kalman decoder across days (monkey Indy)")
    ax.legend(fontsize=8, loc="upper right")
    fig.savefig(path, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
