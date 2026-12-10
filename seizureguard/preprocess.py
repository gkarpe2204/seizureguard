"""Filtering and downsampling. Designed so the same steps can run on an FPGA or Jetson."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt, decimate

FS_IN = 256
FS_OUT = 128   # 0.5-40 Hz content survives a 2x downsample, and it halves the compute


def preprocess(x: np.ndarray, fs: int = FS_IN) -> np.ndarray:
    """Band-pass 0.5-40 Hz, remove 60 Hz mains, downsample to 128 Hz. x: [channels, samples]."""
    sos = butter(4, [0.5, 40.0], btype="band", fs=fs, output="sos")
    x = sosfiltfilt(sos, x, axis=-1)
    b, a = iirnotch(60.0, 30.0, fs=fs)
    x = filtfilt(b, a, x, axis=-1)
    x = decimate(x, fs // FS_OUT, axis=-1, zero_phase=True)
    return x.astype(np.float32)
