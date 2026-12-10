import numpy as np
import torch

from seizureguard.chbmit import parse_summary
from seizureguard.features import FEATURE_NAMES, window_features
from seizureguard.models import TemporalCNN
from seizureguard.postprocess import alarms, score_record
from seizureguard.windows import stack_windows, window_labels, window_starts

SUMMARY = """File Name: chb01_03.edf
Number of Seizures in File: 1
Seizure Start Time: 2996 seconds
Seizure End Time: 3036 seconds

File Name: chb10_12.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 100 seconds
Seizure 1 End Time: 150 seconds
Seizure 2 Start Time: 900 seconds
Seizure 2 End Time: 950 seconds
"""


def test_parse_summary_both_formats(tmp_path):
    f = tmp_path / "s.txt"; f.write_text(SUMMARY)
    s = parse_summary(f)
    assert s["chb01_03"] == [(2996.0, 3036.0)]
    assert s["chb10_12"] == [(100.0, 150.0), (900.0, 950.0)]


def test_window_labels_need_half_overlap():
    starts = window_starts(128 * 20, 128)           # 2 s windows every 1 s
    y = window_labels(starts, 128, [(5.0, 8.0)])
    assert y[4] == 1 and y[6] == 1 and y[2] == 0     # window 4-6 s overlaps 1 s -> positive


def test_features_shape():
    x = np.random.default_rng(0).normal(size=(18, 128 * 10)).astype(np.float32)
    w = stack_windows(x, window_starts(x.shape[1], 128), 128)
    assert window_features(w, 128).shape == (len(w), 18 * len(FEATURE_NAMES))


def test_alarm_needs_consecutive_windows():
    assert alarms(np.array([1, 1, 0, 1, 1, 1, 0])).tolist() == [0, 0, 0, 0, 0, 1, 0]


def test_event_scoring():
    a = np.array([0, 0, 1, 1, 0, 0, 1, 0]); t = np.arange(len(a), dtype=float) + 2
    r = score_record(a, t, [(3.0, 6.0)])
    assert r["detected"] == 1 and r["latencies"] == [1.0] and r["false_alarms"] == 1


def test_cnn_shape():
    assert TemporalCNN()(torch.zeros(4, 18, 256)).shape == (4,)
