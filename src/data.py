"""Data loading and preprocessing."""
import numpy as np

from dataclasses import dataclass, field


def load_session(path):
    """Read a session .mat file."""
    try:
        import h5py
        with h5py.File(path, "r") as f:
            out = {k: f[k][()].T for k in ("cursor_pos", "target_pos")}
            out["t"] = f["t"][()].ravel()
            out["chan_names"] = ["".join(chr(c) for c in f[r][()].ravel()) for r in f["chan_names"][()].ravel()]
            refs = f["spikes"][()]
            empty = lambda ds: bool(ds.attrs.get("MATLAB_empty", 0)) or ds.dtype.kind in "ui"
            out["spikes"] = [[np.array([]) if empty(f[refs[u, c]]) else f[refs[u, c]][()].ravel().astype(float)
                              for u in range(refs.shape[0])] for c in range(refs.shape[1])]
        return out
    except OSError:
        from scipy.io import loadmat
        m = loadmat(path, squeeze_me=False)
        sp = m["spikes"]
        return {"t": m["t"].ravel().astype(float),
                "cursor_pos": np.asarray(m["cursor_pos"], float), "target_pos": np.asarray(m["target_pos"], float),
                "chan_names": [str(np.asarray(c).ravel()[0]) for c in m["chan_names"].ravel()],
                "spikes": [[np.asarray(sp[c, u], float).ravel() for u in range(sp.shape[1])] for c in range(sp.shape[0])]}


@dataclass
class Binned:
    counts: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    bin_centers: np.ndarray
    chan_names: list = field(default_factory=list)
    bin_size: float = 0.05
    notes: dict = field(default_factory=dict)


def bin_session(sess, bin_size=0.05):
    """Bin M1 spikes and cursor position."""
    t = sess["t"]
    edges = np.arange(t[0], t[-1] + 1e-9, bin_size)
    centers = 0.5 * (edges[:-1] + edges[1:])
    T = len(centers)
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
    vel = np.gradient(pos, bin_size, axis=0)
    keep = [i for i, n in enumerate(sess["chan_names"]) if n.split()[0] == "M1"]
    counts = np.stack([np.histogram(np.concatenate([u for u in sess["spikes"][c] if u.size] or [np.array([])]), edges)[0]
                       for c in keep], axis=1).astype(float)
    return Binned(counts, pos, vel, centers, [sess["chan_names"][c] for c in keep], bin_size,
                  {"missing_kinematic_bins_interpolated": n_missing, "n_bins": T})


def chronological_split(T, train=0.7, val=0.1):
    a, b = int(train * T), int((train + val) * T)
    return np.arange(0, a), np.arange(a, b), np.arange(b, T)


def smooth_causal(x, method="none", window=3, alpha=0.5):
    """Causal smoothing."""
    if method == "none":
        return x.copy()
    out = np.empty_like(x, dtype=float)
    if method == "ma":
        c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
        for t in range(len(x)):
            lo = max(0, t + 1 - window)
            out[t] = (c[t + 1] - c[lo]) / (t + 1 - lo)
    else:
        out[0] = x[0]
        for t in range(1, len(x)):
            out[t] = alpha * x[t] + (1 - alpha) * out[t - 1]
    return out


def make_features(counts, transform="sqrt", smooth=("none", 3, 0.5)):
    Y = np.sqrt(counts) if transform == "sqrt" else counts.astype(float)
    return smooth_causal(Y, *smooth)
