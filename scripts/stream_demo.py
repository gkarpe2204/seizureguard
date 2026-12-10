"""Replay a held-out CHB-MIT recording through the streaming detector, one second at a time.

Trains the SVM on the patient's other recordings, then streams the chosen one and reports
when alarms fire relative to the expert-marked seizure and how long each step took.

Usage: python scripts/stream_demo.py --patient chb01 --record chb01_03
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from seizureguard.chbmit import list_records, read_edf
from seizureguard.data import load_patient
from seizureguard.models import svm_detector
from seizureguard.realtime import StreamingDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--patient", default="chb01")
    ap.add_argument("--record", default="chb01_03")
    ap.add_argument("--out", type=Path, default=Path("results/stream_demo.json"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    train = [r for r in load_patient(a.cache, a.patient) if r["name"] != a.record]
    X = np.concatenate([r["feats"] for r in train]); y = np.concatenate([r["labels"] for r in train])
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    idx = np.r_[pos, rng.choice(neg, min(len(neg), 20 * len(pos), 20000), replace=False)]
    clf = svm_detector().fit(X[idx], y[idx])
    rec = next(r for r in list_records(a.raw, a.patient) if r.name == a.record)
    x = read_edf(rec.path)
    det = StreamingDetector(clf)
    fired, scores = [], []
    for sec in range(x.shape[1] // 256):
        score, alarm = det.push(x[:, sec * 256:(sec + 1) * 256])
        scores.append(round(score, 3))
        if alarm and (not fired or sec - fired[-1] > 60):
            fired.append(sec + 1)
    onset, end = rec.seizures[0]
    ms = np.array(det.step_ms[5:])
    summary = {"record": a.record, "seizure_s": [onset, end], "alarms_s": fired,
               "latency_s": next((t - onset for t in fired if onset <= t <= end), None),
               "false_alarms": [t for t in fired if not any(s <= t <= e for s, e in rec.seizures)],
               "step_ms_p50": round(float(np.percentile(ms, 50)), 2), "step_ms_p95": round(float(np.percentile(ms, 95)), 2)}
    print(json.dumps(summary, indent=1))
    a.out.parent.mkdir(exist_ok=True)
    a.out.write_text(json.dumps(summary | {"scores": scores}))


if __name__ == "__main__":
    main()
