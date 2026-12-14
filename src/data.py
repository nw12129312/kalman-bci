"""Loading and preprocessing for the O'Doherty et al. (2017) reaching dataset.

Dataset: "Nonhuman Primate Reaching with Multichannel Sensorimotor Cortex
Electrophysiology", Zenodo doi:10.5281/zenodo.583331 (version used here) /
10.5281/zenodo.788569.

Each session file (e.g. indy_20160407_02.mat) is a MATLAB v7.3 (HDF5) file with
  t          (k,)      kinematic timestamps in seconds, 250 Hz
  cursor_pos (k, 2)    cursor x, y in mm  (affine transform of fingertip x, y)
  finger_pos (k, 3|6)  fingertip (z, -x, -y) in cm
  target_pos (k, 2)    target x, y in mm
  chan_names (n,)      e.g. "M1 001", "S1 017"
  spikes     (n, u)    spike times (s); unit 0 = unsorted, 1.. = sorted units
Older-format (v5) .mat files are also handled through scipy.io.loadmat.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _h5_is_empty(ds) -> bool:
    # MATLAB stores an empty array as a uint64 vector of its dimensions,
    # flagged with the MATLAB_empty attribute.
    return bool(ds.attrs.get("MATLAB_empty", 0)) or ds.dtype.kind in "ui"


def load_session(path: str) -> dict:
    """Return a dict with t, cursor_pos, finger_pos, target_pos, chan_names, spikes.

    spikes is a list (one entry per channel) of lists of 1-D arrays
    (one per unit, unit 0 = unsorted threshold crossings).
    """
    try:
        import h5py

        with h5py.File(path, "r") as f:
            out = {
                "t": f["t"][()].ravel(),
                "cursor_pos": f["cursor_pos"][()].T,
                "finger_pos": f["finger_pos"][()].T,
                "target_pos": f["target_pos"][()].T,
            }
            out["chan_names"] = [
                "".join(chr(c) for c in f[r][()].ravel()) for r in f["chan_names"][()].ravel()
            ]
            refs = f["spikes"][()]  # HDF5 shape is (units, channels)
            n_units, n_chan = refs.shape
            spikes = []
            for c in range(n_chan):
                units = []
                for u in range(n_units):
                    ds = f[refs[u, c]]
                    units.append(np.array([]) if _h5_is_empty(ds) else ds[()].ravel().astype(float))
                spikes.append(units)
            out["spikes"] = spikes
        return out
    except OSError:
        pass  # not HDF5 -> try the pre-v7.3 format

    from scipy.io import loadmat

    m = loadmat(path, squeeze_me=False)
    out = {
        "t": m["t"].ravel().astype(float),
        "cursor_pos": np.asarray(m["cursor_pos"], float),
        "finger_pos": np.asarray(m["finger_pos"], float),
        "target_pos": np.asarray(m["target_pos"], float),
        "chan_names": [str(np.asarray(c).ravel()[0]) for c in m["chan_names"].ravel()],
    }
    sp = m["spikes"]  # (channels, units) object array
    out["spikes"] = [
        [np.asarray(sp[c, u], float).ravel() for u in range(sp.shape[1])] for c in range(sp.shape[0])
    ]
    return out


# ---------------------------------------------------------------------------
# Binning
# ---------------------------------------------------------------------------
@dataclass
class Binned:
    """A session cut into fixed-width time bins."""

    counts: np.ndarray            # (T, N) spike counts per bin
    pos: np.ndarray               # (T, 2) cursor position, mm
    vel: np.ndarray               # (T, 2) cursor velocity, mm/s
    target: np.ndarray            # (T, 2) target position, mm
    bin_centers: np.ndarray       # (T,) seconds
    chan_names: list = field(default_factory=list)
    bin_size: float = 0.05
    notes: dict = field(default_factory=dict)

    @property
    def rates(self) -> np.ndarray:
        return self.counts / self.bin_size


def bin_session(
    sess: dict,
    bin_size: float = 0.05,
    units: str = "all",
    arrays: tuple = ("M1",),
) -> Binned:
    """Bin spikes and kinematics.

    units  : "all"      -> sum unsorted + sorted units per channel (multi-unit
                           threshold crossings; channels are stable across days)
             "sorted"   -> sorted units only, one column per unit
    arrays : which arrays to keep, e.g. ("M1",) or ("M1", "S1").
    """
    t = sess["t"]
    edges = np.arange(t[0], t[-1] + 1e-9, bin_size)
    centers = 0.5 * (edges[:-1] + edges[1:])
    T = len(centers)

    # Kinematics: mean of the 250 Hz samples inside each bin; fill any gaps
    # (NaN samples or empty bins) by linear interpolation in time.
    idx = np.digitize(t, edges) - 1
    ok = (idx >= 0) & (idx < T)

    def bin_mean(x):
        x = np.asarray(x, float)
        out = np.full((T, x.shape[1]), np.nan)
        for d in range(x.shape[1]):
            good = ok & ~np.isnan(x[:, d])
            s = np.bincount(idx[good], weights=x[good, d], minlength=T)
            n = np.bincount(idx[good], minlength=T)
            with np.errstate(invalid="ignore"):
                out[:, d] = s / n
        return out

    pos = bin_mean(sess["cursor_pos"])
    target = bin_mean(sess["target_pos"])
    n_missing = int(np.isnan(pos).any(axis=1).sum())
    for arr in (pos, target):
        for d in range(arr.shape[1]):
            bad = np.isnan(arr[:, d])
            if bad.any() and (~bad).any():
                arr[bad, d] = np.interp(centers[bad], centers[~bad], arr[~bad, d])
    vel = np.gradient(pos, bin_size, axis=0)  # mm/s, central differences

    # Spikes
    keep = [i for i, n in enumerate(sess["chan_names"]) if n.split()[0] in arrays]
    cols, names = [], []
    for c in keep:
        unit_list = sess["spikes"][c]
        if units == "all":
            st = np.concatenate([u for u in unit_list if u.size] or [np.array([])])
            cols.append(np.histogram(st, edges)[0])
            names.append(sess["chan_names"][c])
        elif units == "sorted":
            for k, u in enumerate(unit_list[1:], start=1):
                if u.size:
                    cols.append(np.histogram(u, edges)[0])
                    names.append(f"{sess['chan_names'][c]} u{k}")
        else:
            raise ValueError(units)
    counts = np.stack(cols, axis=1).astype(float)

    return Binned(
        counts=counts,
        pos=pos,
        vel=vel,
        target=target,
        bin_centers=centers,
        chan_names=names,
        bin_size=bin_size,
        notes={"missing_kinematic_bins_interpolated": n_missing, "n_bins": T},
    )


# ---------------------------------------------------------------------------
# Feature transforms used by the decoders
# ---------------------------------------------------------------------------
def chronological_split(T: int, train: float = 0.7, val: float = 0.1):
    """Index arrays for a chronological train / validation / test split."""
    a, b = int(train * T), int((train + val) * T)
    return np.arange(0, a), np.arange(a, b), np.arange(b, T)


def active_channels(counts_train: np.ndarray, bin_size: float, min_rate_hz: float = 0.5) -> np.ndarray:
    """Boolean mask of channels firing at least min_rate_hz in the training data."""
    return counts_train.mean(axis=0) / bin_size >= min_rate_hz


def smooth_causal(x: np.ndarray, method: str = "none", window: int = 3, alpha: float = 0.5) -> np.ndarray:
    """Causal smoothing along time (axis 0) so the decoder stays real-time valid.

    method: "none" | "ma" (trailing moving average of `window` bins)
            | "exp" (simple exponential smoothing, s_t = a*x_t + (1-a)*s_{t-1})
    """
    if method == "none":
        return x.copy()
    if method == "ma":
        c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
        out = np.empty_like(x, dtype=float)
        for t in range(x.shape[0]):
            lo = max(0, t + 1 - window)
            out[t] = (c[t + 1] - c[lo]) / (t + 1 - lo)
        return out
    if method == "exp":
        out = np.empty_like(x, dtype=float)
        out[0] = x[0]
        for t in range(1, x.shape[0]):
            out[t] = alpha * x[t] + (1 - alpha) * out[t - 1]
        return out
    raise ValueError(method)


def apply_lag(neural: np.ndarray, kin: np.ndarray, lag_bins: int):
    """Pair neural bin t with kinematics at bin t + lag (neural activity leads movement)."""
    if lag_bins == 0:
        return neural, kin
    return neural[:-lag_bins], kin[lag_bins:]
