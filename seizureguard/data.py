"""Loading cached recordings and building patient-specific cross-validation folds."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .preprocess import FS_OUT
from .windows import WINDOW_S


def load_patient(cache: Path, patient: str) -> list[dict]:
    names = json.loads((Path(cache) / "index.json").read_text())[patient]
    recs = []
    for n in names:
        d = np.load(Path(cache) / patient / f"{n}.npz")
        recs.append({k: d[k] for k in d.files} | {"name": n})
    return recs


def folds(recs: list[dict]) -> list[list[int]]:
    """One fold per seizure recording; seizure-free recordings are spread evenly across folds.

    Every hour of EEG is tested exactly once, by a model that never saw it, so false alarms
    per hour are measured on the patient's full recording time.
    """
    sz = [i for i, r in enumerate(recs) if len(r["seizures"])]
    free = [i for i, r in enumerate(recs) if not len(r["seizures"])]
    out = [[i] for i in sz]
    for j, i in enumerate(free):
        out[j % len(out)].append(i)
    return out


def window_end_s(rec: dict) -> np.ndarray:
    return rec["starts"] / FS_OUT + WINDOW_S


def raw_windows(rec: dict, idx: np.ndarray, offset: int = 0) -> np.ndarray:
    """2 s raw windows [n, 18, 256] from the cached 128 Hz signal; offset shifts the start (augmentation)."""
    w = int(WINDOW_S * FS_OUT)
    st = np.clip(rec["starts"][idx] + offset, 0, rec["signal"].shape[1] - w)
    return rec["signal"][:, st[:, None] + np.arange(w)].transpose(1, 0, 2).astype(np.float32)
