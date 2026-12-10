"""Patient-specific cross-validation for the SVM and CNN detectors.

For each patient, each fold holds out one seizure recording plus a share of seizure-free recordings,
trains on everything else, and replays the held-out hours second by second.

Usage: python scripts/run_cv.py --model svm   (or cnn)  [--patients chb01 ...]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from seizureguard.data import folds, load_patient, raw_windows, window_end_s
from seizureguard.models import TemporalCNN, svm_detector
from seizureguard.postprocess import alarms, score_record

RNG = np.random.default_rng(0)


def svm_fold(train, test):
    X = np.concatenate([r["feats"] for r in train]); y = np.concatenate([r["labels"] for r in train])
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    neg = RNG.choice(neg, min(len(neg), 20 * len(pos), 20000), replace=False)
    idx = np.r_[pos, neg]
    clf = svm_detector().fit(X[idx], y[idx])
    return [clf.decision_function(r["feats"]) for r in test], 0.0


def cnn_fold(train, test, epochs=6):
    torch.manual_seed(0)
    xs, ys = [], []
    for r in train:
        pos = np.flatnonzero(r["labels"] == 1); neg = np.flatnonzero(r["labels"] == 0)
        for off in (-64, -32, 0, 32, 64):          # shift seizure windows by up to 0.5 s
            if len(pos):
                xs.append(raw_windows(r, pos, off)); ys.append(np.ones(len(pos)))
        k = min(len(neg), max(6 * 5 * len(pos), 150))
        sel = RNG.choice(neg, k, replace=False)
        xs.append(raw_windows(r, sel)); ys.append(np.zeros(k))
    X = np.concatenate(xs); y = np.concatenate(ys).astype(np.float32)
    scale = float(np.median(X[y == 0].std(axis=-1))) + 1e-6
    X = torch.from_numpy(X / scale); Y = torch.from_numpy(y)
    model = TemporalCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y == 0).sum() / max((y == 1).sum(), 1)))
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(X)).split(256):
            opt.zero_grad(); lossf(model(X[b]), Y[b]).backward(); opt.step()
    model.eval(); outs = []
    with torch.no_grad():
        for r in test:
            all_idx = np.arange(len(r["labels"]))
            logits = [model(torch.from_numpy(raw_windows(r, c) / scale)).numpy() for c in np.array_split(all_idx, max(1, len(all_idx) // 2000))]
            outs.append(np.concatenate(logits))
    return outs, scale, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["svm", "cnn"], required=True)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--patients", nargs="+", default=["chb01", "chb03", "chb05", "chb08", "chb10"])
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--max-folds", type=int, default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    a.out.mkdir(exist_ok=True)
    report = {}
    for p in a.patients:
        recs = load_patient(a.cache, p); t0 = time.time()
        per = {"seizures": 0, "detected": 0, "latencies": [], "false_alarms": 0, "hours": 0.0, "traces": {}}
        for k, fold in enumerate(folds(recs)[: a.max_folds]):
            test = [recs[i] for i in fold]; train = [r for i, r in enumerate(recs) if i not in fold]
            if a.model == "svm":
                scores, _ = svm_fold(train, test)
            else:
                scores, _, model = cnn_fold(train, test)
            for r, s in zip(test, scores):
                pred = (s > 0).astype(np.int8)
                res = score_record(alarms(pred), window_end_s(r), r["seizures"].tolist())
                for key in ("seizures", "detected", "false_alarms"):
                    per[key] += res[key]
                per["latencies"] += res["latencies"]; per["hours"] += len(r["labels"]) / 3600
                if len(r["seizures"]):
                    per["traces"][r["name"]] = np.round(s, 3).tolist()
        per["sensitivity"] = per["detected"] / per["seizures"]
        per["fa_per_hour"] = per["false_alarms"] / per["hours"]
        per["median_latency_s"] = float(np.median(per["latencies"])) if per["latencies"] else None
        report[p] = per
        print(f"{a.model} {p}: detected {per['detected']}/{per['seizures']}, "
              f"FA/h {per['fa_per_hour']:.2f}, median latency {per['median_latency_s']} s "
              f"({per['hours']:.0f} h, {time.time() - t0:.0f} s)", flush=True)
    (a.out / f"cv_{a.model}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
