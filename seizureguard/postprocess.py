"""Turning per-second window decisions into alarms, and scoring alarms against expert labels."""
from __future__ import annotations

import numpy as np


def alarms(pred: np.ndarray, consecutive: int = 3) -> np.ndarray:
    """Raise an alarm only after `consecutive` positive windows in a row (3 = 3 s at a 1 s hop).

    This is the main lever against false alarms on a wearable, at the cost of a few seconds of delay.
    """
    out = np.zeros(len(pred), dtype=np.int8)
    run = 0
    for i, p in enumerate(pred):
        run = run + 1 if p else 0
        out[i] = run >= consecutive
    return out


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def score_record(alarm: np.ndarray, window_end_s: np.ndarray, seizures) -> dict:
    """Event-level scoring for one recording.

    A seizure counts as detected if an alarm is active at any point during it; latency is the time
    from expert-marked onset to the first alarm. An alarm episode that overlaps no seizure is a false alarm.
    """
    episodes = [(window_end_s[a], window_end_s[b - 1]) for a, b in runs(alarm)]
    detected, latencies = 0, []
    for s, e in seizures:
        hits = [max(0.0, a - s) for a, b in episodes if a <= e and b >= s]
        if hits:
            detected += 1
            latencies.append(min(hits))
    false = sum(1 for a, b in episodes if not any(a <= e and b >= s for s, e in seizures))
    return {"seizures": len(seizures), "detected": detected, "latencies": latencies, "false_alarms": false}
