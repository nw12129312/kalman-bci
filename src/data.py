"""Loading and preprocessing for the O'Doherty et al. (2017) reaching dataset
(Zenodo doi:10.5281/zenodo.583331). Each session .mat file holds kinematic
timestamps t (250 Hz), cursor_pos and target_pos (mm), chan_names, and
spikes[unit][channel] spike times (unit 0 = unsorted)."""
import numpy as np

from dataclasses import dataclass, field


def load_session(path):
    """Read one session .mat file: t, cursor_pos, target_pos, chan_names, spikes.

    spikes[c][u] holds the spike times of unit u on channel c (unit 0 = unsorted).
    Files are MATLAB v7.3 (HDF5); older v5 files are read with scipy.
    """
    try:
        import h5py
        with h5py.File(path, "r") as f:
            out = {k: f[k][()].T for k in ("cursor_pos", "target_pos")}
            out["t"] = f["t"][()].ravel()
            out["chan_names"] = ["".join(chr(c) for c in f[r][()].ravel()) for r in f["chan_names"][()].ravel()]
            refs = f["spikes"][()]  # (units, channels)
            # MATLAB stores an empty array as a uint vector of its dimensions
            empty = lambda ds: bool(ds.attrs.get("MATLAB_empty", 0)) or ds.dtype.kind in "ui"
            out["spikes"] = [[np.array([]) if empty(f[refs[u, c]]) else f[refs[u, c]][()].ravel().astype(float)
                              for u in range(refs.shape[0])] for c in range(refs.shape[1])]
        return out
    except OSError:  # not HDF5
        from scipy.io import loadmat
        m = loadmat(path, squeeze_me=False)
        sp = m["spikes"]
        return {"t": m["t"].ravel().astype(float),
                "cursor_pos": np.asarray(m["cursor_pos"], float), "target_pos": np.asarray(m["target_pos"], float),
                "chan_names": [str(np.asarray(c).ravel()[0]) for c in m["chan_names"].ravel()],
                "spikes": [[np.asarray(sp[c, u], float).ravel() for u in range(sp.shape[1])] for c in range(sp.shape[0])]}


@dataclass
class Binned:
    counts: np.ndarray        # (T, N) spike counts per bin
    pos: np.ndarray           # (T, 2) cursor position, mm
    vel: np.ndarray           # (T, 2) cursor velocity, mm/s
    bin_centers: np.ndarray   # (T,) seconds
    chan_names: list = field(default_factory=list)
    bin_size: float = 0.05
    notes: dict = field(default_factory=dict)


def bin_session(sess, bin_size=0.05):
    """Bin M1 spikes (all units on an electrode summed) and cursor kinematics."""
    t = sess["t"]
    edges = np.arange(t[0], t[-1] + 1e-9, bin_size)
    centers = 0.5 * (edges[:-1] + edges[1:])
    T = len(centers)
    # kinematics: mean of the 250 Hz samples in each bin; gaps filled by linear interpolation
    idx = np.digitize(t, edges) - 1
    ok = (idx >= 0) & (idx < T)
    pos = np.full((T, 2), np.nan)
    for d in range(2):
        x = np.asarray(sess["cursor_pos"], float)[:, d]
        good = ok & ~np.isnan(x)
        with np.errstate(invalid="ignore"):
            pos[:, d] = np.bincount(idx[good], weights=x[good], minlength=T) / np.bincount(idx[good], minlength=T)
    n_missing = int(np.isnan(pos).any(axis=1).sum())
    for d in range(2):
        bad = np.isnan(pos[:, d])
        if bad.any() and (~bad).any():
            pos[bad, d] = np.interp(centers[bad], centers[~bad], pos[~bad, d])
    vel = np.gradient(pos, bin_size, axis=0)  # mm/s
    keep = [i for i, n in enumerate(sess["chan_names"]) if n.split()[0] == "M1"]
    counts = np.stack([np.histogram(np.concatenate([u for u in sess["spikes"][c] if u.size] or [np.array([])]), edges)[0]
                       for c in keep], axis=1).astype(float)
    return Binned(counts, pos, vel, centers, [sess["chan_names"][c] for c in keep], bin_size,
                  {"missing_kinematic_bins_interpolated": n_missing, "n_bins": T})


def chronological_split(T, train=0.7, val=0.1):
    a, b = int(train * T), int((train + val) * T)
    return np.arange(0, a), np.arange(a, b), np.arange(b, T)


def smooth_causal(x, method="none", window=3, alpha=0.5):
    """Causal smoothing over time: none, trailing moving average, or exponential."""
    if method == "none":
        return x.copy()
    out = np.empty_like(x, dtype=float)
    if method == "ma":
        c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
        for t in range(len(x)):
            lo = max(0, t + 1 - window)
            out[t] = (c[t + 1] - c[lo]) / (t + 1 - lo)
    else:  # "exp": s_t = a x_t + (1 - a) s_{t-1}
        out[0] = x[0]
        for t in range(1, len(x)):
            out[t] = alpha * x[t] + (1 - alpha) * out[t - 1]
    return out


def make_features(counts, transform="sqrt", smooth=("none", 3, 0.5)):
    Y = np.sqrt(counts) if transform == "sqrt" else counts.astype(float)
    return smooth_causal(Y, *smooth)
