"""Streaming detector: feed one second of EEG at a time, get a decision every second.

Offline evaluation uses zero-phase (forward-backward) filters. A device cannot look ahead, so this
class uses causal IIR filters with carried state, a 2 s ring buffer, and the same alarm rule.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos

from .features import window_features
from .preprocess import FS_IN, FS_OUT


@dataclass
class StreamingDetector:
    classifier: object                 # anything with decision_function(features) -> score
    channels: int = 18
    consecutive: int = 3
    buffer: np.ndarray = field(init=False)
    run: int = field(init=False, default=0)
    step_ms: list = field(init=False, default_factory=list)

    def __post_init__(self):
        bp = butter(4, [0.5, 40.0], btype="band", fs=FS_IN, output="sos")
        notch = tf2sos(*iirnotch(60.0, 30.0, fs=FS_IN))
        aa = butter(8, 50.0, fs=FS_IN, output="sos")          # anti-alias before 2x downsample
        self.sos = np.vstack([bp, notch, aa])
        self.zi = np.repeat(sosfilt_zi(self.sos)[:, None, :], self.channels, axis=1) * 0.0
        self.buffer = np.zeros((self.channels, 2 * FS_OUT), dtype=np.float32)

    def push(self, second: np.ndarray) -> tuple[float, bool]:
        """second: [channels, 256] raw samples. Returns (score, alarm)."""
        t0 = time.perf_counter()
        y, self.zi = sosfilt(self.sos, second, axis=-1, zi=self.zi)
        y = y[:, :: FS_IN // FS_OUT].astype(np.float32)
        self.buffer = np.concatenate([self.buffer[:, y.shape[1]:], y], axis=1)
        score = float(self.classifier.decision_function(window_features(self.buffer[None], FS_OUT))[0])
        self.run = self.run + 1 if score > 0 else 0
        self.step_ms.append((time.perf_counter() - t0) * 1000)
        return score, self.run >= self.consecutive
