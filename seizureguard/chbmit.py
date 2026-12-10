"""Reading the CHB-MIT Scalp EEG Database (PhysioNet).

Each patient folder holds hour-long EDF recordings and a summary file that lists the
start and end (in seconds) of every seizure an expert marked in each recording.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyedflib

FS = 256
# The 18 bipolar channels of the standard 10-20 double-banana montage, shared by every recording used here.
CHANNELS = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
            "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
            "FZ-CZ", "CZ-PZ"]
BASE_URL = "https://physionet.org/files/chbmit/1.0.0"


@dataclass
class Record:
    patient: str
    name: str                      # e.g. chb01_03
    path: Path
    seizures: list[tuple[float, float]] = field(default_factory=list)  # (start_s, end_s)


def parse_summary(summary: Path) -> dict[str, list[tuple[float, float]]]:
    """Map recording name -> list of (seizure start, seizure end) in seconds."""
    out: dict[str, list[tuple[float, float]]] = {}
    current = None
    starts: list[float] = []
    for line in summary.read_text(errors="ignore").splitlines():
        m = re.match(r"File Name:\s*(\S+)\.edf", line.strip())
        if m:
            current = m.group(1)
            out[current] = []
            continue
        if current is None:
            continue
        m = re.match(r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)", line.strip())
        if m:
            starts.append(float(m.group(1)))
            continue
        m = re.match(r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)", line.strip())
        if m and starts:
            out[current].append((starts.pop(0), float(m.group(1))))
    return out


def list_records(root: Path, patient: str) -> list[Record]:
    """All recordings of one patient that are on disk, with their seizure times."""
    folder = Path(root) / patient
    seizures = parse_summary(folder / f"{patient}-summary.txt")
    recs = []
    for edf in sorted(folder.glob("*.edf")):
        name = edf.stem
        recs.append(Record(patient, name, edf, seizures.get(name, [])))
    return recs


def read_edf(path: Path) -> np.ndarray:
    """Return the 18 montage channels as float32 microvolts, shape [18, samples]."""
    with pyedflib.EdfReader(str(path)) as r:
        labels = r.getSignalLabels()
        idx = [labels.index(c) for c in CHANNELS]   # first occurrence (T8-P8 appears twice)
        n = min(r.getNSamples()[i] for i in idx)
        return np.stack([r.readSignal(i)[:n] for i in idx]).astype(np.float32)
