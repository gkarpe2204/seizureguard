"""Preprocess every recording once: filtered 128 Hz signal (for the CNN) plus window features and labels (for the SVM).

Usage: python scripts/build_cache.py --raw data/raw --out data/cache --patients chb01 chb03 chb05 chb08 chb10
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from seizureguard.chbmit import list_records, read_edf
from seizureguard.features import window_features
from seizureguard.preprocess import FS_OUT, preprocess
from seizureguard.windows import stack_windows, window_labels, window_starts


def process(args):
    rec, out = args
    dst = out / rec.patient / f"{rec.name}.npz"
    if dst.exists():
        return rec.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    x = preprocess(read_edf(rec.path))
    starts = window_starts(x.shape[1], FS_OUT)
    feats = np.concatenate([window_features(stack_windows(x, s, FS_OUT), FS_OUT)
                            for s in np.array_split(starts, max(1, len(starts) // 600))])
    np.savez(dst, signal=x.astype(np.float16), starts=starts, feats=feats,
             labels=window_labels(starts, FS_OUT, rec.seizures),
             seizures=np.array(rec.seizures, dtype=np.float32).reshape(-1, 2))
    return rec.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/cache"))
    ap.add_argument("--patients", nargs="+", default=["chb01", "chb03", "chb05", "chb08", "chb10"])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    jobs = [(r, a.out) for p in a.patients for r in list_records(a.raw, p)]
    with ProcessPoolExecutor(a.workers) as ex:
        for i, name in enumerate(ex.map(process, jobs), 1):
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} cached", flush=True)
    meta = {p: [r.name for r in list_records(a.raw, p)] for p in a.patients}
    (a.out / "index.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
