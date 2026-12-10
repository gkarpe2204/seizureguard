"""Download CHB-MIT recordings for the chosen patients from PhysioNet (open access, ODC-By 1.0).

Usage: python scripts/download_chbmit.py --patients chb01 chb03 chb05 chb08 chb10 --out data/raw
About 7.7 GB for the five default patients.
"""
from __future__ import annotations

import argparse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://physionet.org/files/chbmit/1.0.0"


def fetch(url: str, dst: Path):
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", nargs="+", default=["chb01", "chb03", "chb05", "chb08", "chb10"])
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    a = ap.parse_args()
    records = urllib.request.urlopen(f"{BASE}/RECORDS").read().decode().split()
    jobs = []
    for p in a.patients:
        jobs.append((f"{BASE}/{p}/{p}-summary.txt", a.out / p / f"{p}-summary.txt"))
        jobs += [(f"{BASE}/{r}", a.out / r) for r in records if r.startswith(p + "/")]
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda j: fetch(*j), jobs))
    print(f"downloaded {len(jobs)} files to {a.out}")


if __name__ == "__main__":
    main()
