"""Figures 1-6 and summary.md for run_experiments.py."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch
from scipy import stats
from statsmodels.tsa.stattools import acf

# One fixed colour per entity across every figure.
INK, INK2, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
TRUTH = "#3d3d3a"
COLORS = {
    "kalman": "#2a78d6", "kalman_untuned": "#86b6ef", "kalman_ss": "#1c5cab",
    "wiener": "#1baf7a", "lstm": "#eb6834",
}
MODEL_COLOR = {
    "Kalman (untuned: raw counts, no lag)": COLORS["kalman_untuned"],
    "Kalman (tuned)": COLORS["kalman"],
    "Kalman (tuned, steady-state gain)": COLORS["kalman_ss"],
    "Wiener filter": COLORS["wiener"],
    "LSTM": COLORS["lstm"],
}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 1.4,
})


def _save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_all(out, b, te, preds, lag_grid, lag_r2, sel, log, test, acf_v, pacf_v, lags_xc, xc,
             rates, tune_r2, pd_angle, z, lb_p, err):
    t = b.bin_centers[te] - b.bin_centers[te[0]]
    truth = b.vel[te]

    # ---- Fig 1: decoded vs true velocity (20 s of test data) ----
    w0 = int(60 / b.bin_size)
    w = slice(w0, w0 + int(20 / b.bin_size))
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True)
    series = [("True", truth, TRUTH, 2.0), ("Kalman (tuned)", preds["kalman"], COLORS["kalman"], 1.3),
              ("Wiener filter", preds["wiener"], COLORS["wiener"], 1.1)]
    if "lstm" in preds:
        series.append(("LSTM", preds["lstm"], COLORS["lstm"], 1.1))
    for d, ax in enumerate(axes):
        for name, y, col, lw in series:
            ax.plot(t[w], y[w, d], color=col, lw=lw, label=name)
        ax.set_ylabel(f"v{'xy'[d]} (mm/s)")
    axes[0].legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.25))
    axes[1].set_xlabel("time into test segment (s)")
    fig.suptitle("Decoded vs. true cursor velocity, 20 s of held-out test data", y=1.06, fontweight="bold")
    _save(fig, out, "fig1_decoded_traces.png")

    # ---- Fig 2: lag sweep ----
    fig, ax = plt.subplots(figsize=(4.6, 3))
    ms = np.array(lag_grid) * 50
    ax.plot(ms, lag_r2, color=COLORS["kalman"], marker="o", ms=5)
    i = lag_grid.index(sel["lag"])
    ax.annotate(f"selected: {ms[i]} ms (R² = {lag_r2[i]:.3f})", (ms[i], lag_r2[i]),
                xytext=(ms[i] + 120, lag_r2[i] + 0.02), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_ylim(top=max(lag_r2) + 0.08)
    ax.set_xlabel("neural-to-movement lag (ms)")
    ax.set_ylabel("validation R² (velocity)")
    ax.set_title("Kalman filter: effect of neural lag")
    _save(fig, out, "fig2_lag_sweep.png")

    # ---- Fig 3: model comparison on test (two panels, never a dual axis) ----
    names = list(test.keys())
    r2 = [test[n]["R2_mean"] for n in names]
    msb = [test[n]["ms_per_bin"] for n in names]
    cols = [MODEL_COLOR[n] for n in names]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    yy = np.arange(len(names))[::-1]
    a1.barh(yy, r2, color=cols, height=0.62)
    for y_, v in zip(yy, r2):
        a1.text(v + 0.01, y_, f"{v:.3f}", va="center", fontsize=8)
    a1.set_yticks(yy, names)
    a1.set_xlim(0, max(r2) * 1.18)
    a1.set_xlabel("test R² (velocity, mean of x and y)")
    a1.set_title("Accuracy")
    a2.barh(yy, msb, color=cols, height=0.62)
    a2.set_xscale("log")
    for y_, v in zip(yy, msb):
        a2.text(v * 1.15, y_, f"{v:.3f} ms", va="center", fontsize=8)
    a2.set_xlim(min(msb) / 2, max(msb) * 8)
    a2.set_xlabel("decode time per 50 ms bin (ms, log scale)")
    a2.set_title("Speed")
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
    _save(fig, out, "fig3_model_comparison.png")

    # ---- Fig 4: diagnostics ----
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.8))
    ac = acf(err[:, 0], nlags=30)
    ci = 1.96 / np.sqrt(len(err))
    axes[0].axhspan(-ci, ci, color=GRID, lw=0, zorder=0, label="95% band if white")
    axes[0].bar(np.arange(1, 31), ac[1:], color=COLORS["kalman"], width=0.6, zorder=2)
    axes[0].legend(fontsize=7.5, loc="upper right")
    axes[0].set_xlabel("lag (50 ms bins)")
    axes[0].set_ylabel("autocorrelation")
    axes[0].set_title("ACF of vx decoding error")
    axes[1].hist(lb_p, bins=np.linspace(0, 1, 21), color=COLORS["kalman"], edgecolor="white", linewidth=1)
    axes[1].axvline(0.05, color=INK2, ls="--", lw=1)
    axes[1].set_xlabel("Ljung–Box p-value (lag 10)")
    axes[1].set_ylabel("channels")
    axes[1].set_title("Innovation whiteness, per channel")
    axes[1].text(0.97, 0.95, f"{(lb_p < 0.05).sum()} of {len(lb_p)} channels\nreject whiteness (p < 0.05)",
                 transform=axes[1].transAxes, ha="right", va="top", fontsize=8)
    rng = np.random.default_rng(0)
    zz = rng.choice(z.ravel(), size=min(4000, z.size), replace=False)
    (osm, osr), _ = stats.probplot(zz, dist="norm")
    axes[2].plot(osm, osr, ".", ms=2, color=COLORS["kalman"], alpha=0.5)
    lim = [osm.min(), osm.max()]
    axes[2].plot(lim, lim, color=INK2, lw=1, label="normal")
    axes[2].legend(fontsize=7.5, loc="upper left")
    axes[2].set_xlabel("normal quantiles")
    axes[2].set_ylabel("standardized innovations")
    axes[2].set_title("Q–Q plot of innovations")
    fig.tight_layout()
    _save(fig, out, "fig4_diagnostics.png")

    # ---- Fig 5: descriptive ----
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.7))
    lags = np.arange(len(acf_v["x"])) * 50
    axes[0].plot(lags, acf_v["x"], color=TRUTH, label="vx")
    axes[0].plot(lags, acf_v["y"], color=TRUTH, ls="--", label="vy")
    axes[0].legend()
    axes[0].set_xlabel("lag (ms)")
    axes[0].set_title("Velocity ACF")
    axes[1].plot(lags_xc * 50, xc, color=COLORS["kalman"], marker="o", ms=4)
    axes[1].axvline(0, color=INK2, lw=0.8)
    axes[1].set_xlabel("lag k (ms); k > 0: neural leads")
    axes[1].set_ylabel("mean |corr|")
    axes[1].set_title("Firing vs. speed cross-corr.")
    axes[2].hist(tune_r2, bins=20, color=COLORS["kalman"], edgecolor="white", linewidth=1)
    axes[2].set_xlabel("R² of rate ~ velocity")
    axes[2].set_ylabel("channels")
    axes[2].set_title("Linear velocity tuning")
    axes[3].hist(pd_angle, bins=np.linspace(-180, 180, 13), color=COLORS["kalman"], edgecolor="white", linewidth=1)
    axes[3].set_xlabel("preferred direction (deg)")
    axes[3].set_title("Preferred directions")
    fig.tight_layout()
    _save(fig, out, "fig5_descriptive.png")

    # ---- Fig 6: validation ablations ----
    steps = [r for r in log if r["step"] != "lag"]
    chosen = {
        "transform": sel["transform"], "smoothing": sel["smooth_label"],
        "noise": "diagonal Q" if sel["diag_Q"] else "full Q",
        "PCA": f"{sel['pca_k']} PCs" if sel["pca_k"] else "none",
    }
    labels = [f"{r['step']}: {r['setting']}" for r in steps]
    vals = [r["R2_mean"] for r in steps]
    cols = [COLORS["kalman"] if chosen.get(r["step"]) == r["setting"] else COLORS["kalman_untuned"] for r in steps]
    fig, ax = plt.subplots(figsize=(5.6, 0.26 * len(steps) + 0.9))
    yy = np.arange(len(steps))[::-1]
    ax.barh(yy, np.clip(vals, 0, None), color=cols, height=0.65)
    for y_, v in zip(yy, vals):
        if v >= 0:
            ax.text(v + 0.006, y_, f"{v:.3f}", va="center", fontsize=7.5)
        else:  # negative R²: worse than predicting the mean; keep it on the chart, labelled
            ax.text(0.006, y_, f"{v:.3f}  (below zero: worse than predicting the mean)", va="center",
                    fontsize=7.5, color=INK)
    ax.set_yticks(yy, labels, fontsize=8)
    ax.set_xlim(0, max(vals) + 0.06)
    ax.set_xlabel("validation R² (velocity)")
    ax.set_title("Kalman settings compared on the validation set")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=COLORS["kalman"], label="selected"), Patch(color=COLORS["kalman_untuned"], label="not selected")],
              loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    _save(fig, out, "fig6_validation_ablations.png")


def write_summary(out, R):
    d, s, t = R["data"], R["selected"], R["test"]
    L = []
    L.append(f"# Results: {R['session']}\n")
    L.append("## Data\n")
    L.append(f"- {d['duration_s']/60:.1f} min of reaching, {d['n_reaches_target_changes']} target changes, "
             f"{d['n_bins']} bins of {int(R['bin_size_s']*1000)} ms")
    L.append(f"- {d['n_active_channels']} of {d['n_M1_channels']} M1 channels kept (≥ 0.5 Hz in training data); "
             f"{d['missing_kinematic_bins_interpolated']} kinematic bins needed interpolation")
    L.append(f"- Chronological split: {d['split_bins']['train']} train / {d['split_bins']['val']} validation / "
             f"{d['split_bins']['test']} test bins\n")
    L.append("## Settings chosen on the validation set\n")
    L.append(f"- Transform: {s['transform']} · lag: {s['lag_ms']} ms · smoothing: {s['smooth_label']} · "
             f"noise model: {'diagonal' if s['diag_Q'] else 'full'} Q · PCA: {s['pca_k'] or 'none'}")
    if "wiener_selected" in R:
        w = R["wiener_selected"]
        L.append(f"- Wiener filter: {w['n_hist_bins']} bins of history, ridge {w['ridge']}")
    if "lstm_selected" in R:
        l_ = R["lstm_selected"]
        L.append(f"- LSTM: {l_['hidden']} hidden units, {l_['seq_len_bins']} bins of history, {l_['epochs']} epochs")
    L.append("\n## Test-set results (velocity)\n")
    L.append("| Model | R² (mean) | R² x | R² y | CC (mean) | RMSE x (mm/s) | RMSE y (mm/s) | ms / bin |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k, v in t.items():
        L.append(f"| {k} | {v['R2_mean']:.3f} | {v['R2_x']:.3f} | {v['R2_y']:.3f} | {v['CC_mean']:.3f} | "
                 f"{v['RMSE_x']:.1f} | {v['RMSE_y']:.1f} | {v['ms_per_bin']:.3f} |")
    p = R["test_position_metrics_kalman_tuned"]
    L.append(f"\nTuned Kalman position decoding: R² = {p['R2_mean']:.3f}, CC = {p['CC_mean']:.3f}\n")
    L.append("## Diagnostics (tuned Kalman, test set)\n")
    for k, v in R["diagnostics"].items():
        L.append(f"- {k}: {v:.3f}" if isinstance(v, float) else f"- {k}: {v}")
    L.append("\n## Descriptive\n")
    for k, v in R["descriptive"].items():
        L.append(f"- {k}: {np.round(v, 3) if not isinstance(v, list) else [round(x, 2) for x in v]}")
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
