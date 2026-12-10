"""Sliding windows and their labels."""
from __future__ import annotations

import numpy as np

WINDOW_S = 2.0   # each decision looks at the last 2 s of EEG
HOP_S = 1.0      # one decision per second


def window_starts(n_samples: int, fs: int, window_s: float = WINDOW_S, hop_s: float = HOP_S) -> np.ndarray:
    w, h = int(window_s * fs), int(hop_s * fs)
    return np.arange(0, n_samples - w + 1, h)


def window_labels(starts: np.ndarray, fs: int, seizures, window_s: float = WINDOW_S) -> np.ndarray:
    """1 if at least half of the window falls inside an expert-marked seizure."""
    t0 = starts / fs
    t1 = t0 + window_s
    y = np.zeros(len(starts), dtype=np.int8)
    for s, e in seizures:
        overlap = np.clip(np.minimum(t1, e) - np.maximum(t0, s), 0, None)
        y |= (overlap >= window_s / 2).astype(np.int8)
    return y


def stack_windows(x: np.ndarray, starts: np.ndarray, fs: int, window_s: float = WINDOW_S) -> np.ndarray:
    w = int(window_s * fs)
    idx = starts[:, None] + np.arange(w)[None, :]
    return x[:, idx].transpose(1, 0, 2)          # [n_windows, channels, samples]
