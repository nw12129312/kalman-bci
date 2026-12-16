#!/usr/bin/env python3
"""How well does the Kalman filter hold up on later days?

Train on day 0, then test on every later session in three ways:
  fixed         use the day-0 decoder as is
  re-centered   update only each channel's average firing rate (no movement data needed)
  recalibrated  refit the neural model (H, Q) on the first 2 minutes of the new day
The first 2 minutes of each later day are used for calibration and never scored.
Only electrodes recorded in every session and active on day 0 are used.

Usage:  python cross_day.py data/indy_*.mat [--recal-min 2] [--sweep 0.5 1 2] [--out results_crossday]
"""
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

BIN, LAG, ALPHA = 0.05, 1, 0.7  # best settings from run_experiments.py


def session_date(path):
    y, m, d = re.search(r"(\d{4})(\d{2})(\d{2})", os.path.basename(path)).groups()
    return date(int(y), int(m), int(d))


def recentered(kf, mean_old, mean_new):
    """Copy of the decoder with each channel's baseline moved to its new average rate."""
    rc = KalmanDecoder()
    rc.__dict__.update({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in kf.__dict__.items()})
    rc.H[:, -1] += mean_new - mean_old
    return rc


def recalibrated(kf, Xc, Yc):
    """Refit H and Q on the new day's data, but keep the day-0 movement model (A, W)."""
    rc = KalmanDecoder().fit(Xc, Yc)
    rc.A, rc.W = kf.A, kf.W
    return rc


def load_sessions(paths):
    """Load and bin every session (sorted by date) and find the electrodes they all share."""
    paths = sorted(paths, key=lambda p: (session_date(p), p))
    D = {}
    for p in paths:
        print("loading", os.path.basename(p), flush=True)
        D[p] = bin_session(load_session(p), BIN)
    shared = [n for n in D[paths[0]].chan_names if all(n in D[p].chan_names for p in paths)]
    return paths, D, shared, {p: [D[p].chan_names.index(n) for n in shared] for p in paths}


def kalman_inputs(counts, X):
    """Smoothed spike counts, each paired with the movement one bin (50 ms) later."""
    return smooth_causal(counts, "exp", alpha=ALPHA)[:-LAG], X[LAG:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--recal-min", type=float, default=2.0)
    ap.add_argument("--sweep", type=float, nargs="*", default=[0.5, 1, 2],
                    help="also report recalibrated R² for these calibration lengths (min)")
    ap.add_argument("--out", default="results_crossday")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sessions, D, shared, idx = load_sessions(a.sessions)
    inputs = lambda p: kalman_inputs(D[p].counts, make_state(D[p].pos, D[p].vel))
    print(f"{len(shared)} M1 electrodes shared by all {len(sessions)} sessions")

    # ---- Day 0: train on the first 70%, test on the last 20% ----
    p0 = sessions[0]
    Y0, X0 = inputs(p0)
    Y0 = Y0[:, idx[p0]]
    tr, _, te = chronological_split(len(Y0))
    keep = Y0[tr].mean(0) / BIN >= 0.5  # keep electrodes firing at least 0.5 Hz
    kf = KalmanDecoder().fit(X0[tr], Y0[tr][:, keep])
    mean0 = Y0[tr][:, keep].mean(0)
    m0 = metrics(X0[te, 2:4], kf.decode(Y0[te][:, keep])[:, 2:4])["R2_mean"]
    minutes = lambda p: round(len(D[p].counts) * BIN / 60, 1)
    rows = [{"session": os.path.basename(p0), "days_after_training": 0, "minutes": minutes(p0),
             "R2_fixed": m0, "R2_recentered": m0, "R2_recalibrated": m0, "note": "day-0 held-out test split"}]

    # ---- Later days ----
    n_cal = int(a.recal_min * 60 / BIN)
    ev = slice(int(max([a.recal_min] + a.sweep) * 60 / BIN), None)  # score the same bins for every method
    for p in sessions[1:]:
        Y, X = inputs(p)
        Y = Y[:, idx[p]][:, keep]
        score = lambda dec: metrics(X[ev, 2:4], dec.decode(Y[ev])[:, 2:4])["R2_mean"]
        row = {"session": os.path.basename(p), "days_after_training": (session_date(p) - session_date(p0)).days,
               "minutes": minutes(p), "R2_fixed": score(kf),
               "R2_recentered": score(recentered(kf, mean0, Y[:n_cal].mean(0))),
               "R2_recalibrated": score(recalibrated(kf, X[:n_cal], Y[:n_cal])),
               "mean_abs_rate_change_hz": float(np.abs(Y[:n_cal].mean(0) - mean0).mean() / BIN)}
        for s in a.sweep:
            k = int(s * 60 / BIN)
            row[f"R2_recalibrated_{s:g}min"] = score(recalibrated(kf, X[:k], Y[:k]))
        rows.append(row)
        print(row, flush=True)

    chans = [n for n, k in zip(shared, keep) if k]
    out = {"trained_on": os.path.basename(p0), "recal_minutes": a.recal_min,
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
    from figures import COLORS

    rows = out["rows"]
    dx = [r["days_after_training"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.axhline(0, color="0.6", lw=0.8)
    series = [("R2_fixed", "day-0 decoder, fixed", COLORS["kalman_untuned"], "o"),
              ("R2_recentered", "re-centered baselines (spikes only)", COLORS["wiener"], "s"),
              ("R2_recalibrated", f"recalibrated H, Q ({out['recal_minutes']:g} min)", COLORS["kalman"], "D")]
    for key, lab, col, mk in series:
        ax.plot(dx, [max(r[key], -1.0) for r in rows], marker=mk, color=col, label=lab, lw=1.6, ms=5)
    lo = min(max(r[k], -1.0) for r in rows for k, *_ in series)
    ax.set_ylim(min(-0.1, lo - 0.05), 0.65)
    ax.set_xlabel("days after training session")
    ax.set_ylabel("velocity R²")
    ax.set_title("Kalman decoder across days (monkey Indy)")
    ax.legend(fontsize=8, loc="upper right")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
