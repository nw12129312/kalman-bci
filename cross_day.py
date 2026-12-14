#!/usr/bin/env python3
"""Across-day stability of the Kalman decoder (proposal question 3).

Train on the first session, then decode every later session two ways:
  * fixed      - the day-1 decoder, unchanged
  * recalib.   - keep A and W (movement model) but refit H and Q (the neural
                 model) on the first `--recal-min` minutes of the new day
Recalibration data are excluded from scoring, so both are scored on the same bins.

Uses channel-level counts (all units summed per electrode) because sorted units
are not matched across days, while electrode channels are.

Usage:
    python cross_day.py data/indy_20160407_02.mat data/indy_20160411_01.mat ... [--out results_crossday]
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
from data import bin_session, load_session, smooth_causal  # noqa: E402
from kalman import KalmanDecoder, make_state  # noqa: E402

BIN, LAG, ALPHA = 0.05, 1, 0.7  # settings selected on day 1's validation set


def session_date(path):
    m = re.search(r"(\d{8})", os.path.basename(path))
    return date(int(m[1][:4]), int(m[1][4:6]), int(m[1][6:])) if m else None


def prep(path):
    b = bin_session(load_session(path), BIN, units="all", arrays=("M1",))
    Y = smooth_causal(b.counts, "exp", alpha=ALPHA)
    X = make_state(b.pos, b.vel)
    return Y[:-LAG], X[LAG:], b.chan_names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--recal-min", type=float, default=2.0)
    ap.add_argument("--out", default="results_crossday")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sessions = sorted(a.sessions, key=lambda p: (session_date(p) or date.min, p))

    Y0, X0, names0 = prep(sessions[0])
    keep = Y0.mean(0) / BIN >= 0.5
    kf = KalmanDecoder().fit(X0, Y0[:, keep])
    d0 = session_date(sessions[0])
    rows = []
    for p in sessions[1:]:
        Y, X, names = prep(p)
        if names != names0:
            print(f"skip {p}: channel layout differs")
            continue
        Y = Y[:, keep]
        n_cal = int(a.recal_min * 60 / BIN)
        ev = slice(n_cal, None)
        fixed = metrics(X[ev, 2:4], kf.decode(Y[ev])[:, 2:4])
        rc = KalmanDecoder().fit(X[:n_cal], Y[:n_cal])
        rc.A, rc.W, rc.x0, rc.P0 = kf.A, kf.W, kf.x0, kf.P0   # keep day-1 movement model
        recal = metrics(X[ev, 2:4], rc.decode(Y[ev])[:, 2:4])
        dd = (session_date(p) - d0).days if d0 and session_date(p) else None
        rows.append({"session": os.path.basename(p), "days_after_training": dd,
                     "R2_fixed": fixed["R2_mean"], "R2_recalibrated": recal["R2_mean"]})
        print(rows[-1])

    with open(os.path.join(a.out, "cross_day.json"), "w") as f:
        json.dump({"trained_on": os.path.basename(sessions[0]), "recal_minutes": a.recal_min, "rows": rows}, f, indent=2)
    if rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
        import figures  # noqa: F401  (applies the shared style)
        dx = [r["days_after_training"] for r in rows]
        fig, ax = plt.subplots(figsize=(4.8, 3))
        ax.plot(dx, [r["R2_fixed"] for r in rows], "o-", color=figures.C["kalman_untuned"], label="day-1 decoder, fixed")
        ax.plot(dx, [r["R2_recalibrated"] for r in rows], "o-", color=figures.C["kalman"],
                label=f"recalibrated ({a.recal_min:g} min of new data)")
        ax.set_xlabel("days after training session")
        ax.set_ylabel("test R² (velocity)")
        ax.set_title("Decoder stability across days")
        ax.legend(fontsize=8)
        fig.savefig(os.path.join(a.out, "fig7_cross_day.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
