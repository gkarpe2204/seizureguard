"""The two detectors: an SVM on hand-crafted features and a small temporal CNN on raw EEG."""
from __future__ import annotations

import torch
from torch import nn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def svm_detector(C: float = 1.0):
    """RBF SVM; class_weight balances the rare seizure windows against hours of normal EEG."""
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma="scale", class_weight="balanced"))


class TemporalCNN(nn.Module):
    """Depthwise-separable 1-D convolutions with growing dilation (about 9.7k parameters).

    Input [batch, 18 channels, 256 samples] = 2 s of EEG at 128 Hz. Output: seizure logit.
    Small and convolution-only, so it exports cleanly to ONNX/TensorRT for Jetson.
    """

    def __init__(self, channels: int = 18, width: int = 48):
        super().__init__()
        def block(c_in, c_out, dilation):
            return nn.Sequential(
                nn.Conv1d(c_in, c_in, 7, padding=3 * dilation, dilation=dilation, groups=c_in),
                nn.Conv1d(c_in, c_out, 1), nn.BatchNorm1d(c_out), nn.GELU(), nn.MaxPool1d(2))
        self.body = nn.Sequential(block(channels, width, 1), block(width, width, 2),
                                  block(width, width, 4), block(width, width, 8))
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x)).squeeze(-1)
