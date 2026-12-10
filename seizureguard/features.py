"""Hand-crafted EEG features for the SVM detector.

All of them are cheap sums and FFT bins, which is what makes them suitable for FPGA offload.
"""
from __future__ import annotations

import numpy as np

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}
FEATURE_NAMES = ["line_length", "log_variance"] + [f"rel_{b}" for b in BANDS] + ["log_total_power"]


def window_features(win: np.ndarray, fs: int) -> np.ndarray:
    """win: [n, channels, samples] -> [n, channels * 8] features."""
    ll = np.log1p(np.abs(np.diff(win, axis=-1)).mean(axis=-1))
    var = np.log1p(win.var(axis=-1))
    spec = np.abs(np.fft.rfft(win * np.hanning(win.shape[-1]), axis=-1)) ** 2
    freqs = np.fft.rfftfreq(win.shape[-1], 1 / fs)
    total = spec[..., (freqs >= 0.5) & (freqs < 40)].sum(axis=-1) + 1e-9
    rel = [spec[..., (freqs >= lo) & (freqs < hi)].sum(axis=-1) / total for lo, hi in BANDS.values()]
    feats = np.stack([ll, var, *rel, np.log(total)], axis=-1)    # [n, channels, 8]
    return feats.reshape(len(win), -1).astype(np.float32)
