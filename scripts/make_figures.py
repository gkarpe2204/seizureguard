"""Results tables and figures from results/cv_*.json. Usage: python scripts/make_figures.py"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from seizureguard.chbmit import CHANNELS
from seizureguard.data import load_patient

R = Path("results"); F = Path("docs"); F.mkdir(exist_ok=True)
INK, MUTE, BLUE, RED, LINE = "#141414", "#6b6a66", "#2546f0", "#e2402f", "#e2e0d8"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTE, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE})
models = {m: json.loads((R / f"cv_{m}.json").read_text()) for m in ("svm", "cnn") if (R / f"cv_{m}.json").exists()}
names = {"svm": "SVM (features)", "cnn": "Temporal CNN (raw EEG)"}
patients = list(next(iter(models.values())))


def totals(rep):
    sz = sum(v["seizures"] for v in rep.values()); det = sum(v["detected"] for v in rep.values())
    fa = sum(v["false_alarms"] for v in rep.values()); h = sum(v["hours"] for v in rep.values())
    lat = [x for v in rep.values() for x in v["latencies"]]
    return {"seizures": sz, "detected": det, "sensitivity": det / sz, "false_alarms": fa, "hours": h,
            "fa_per_hour": fa / h, "median_latency_s": float(np.median(lat)), "mean_latency_s": float(np.mean(lat))}


summary = {m: {"overall": totals(rep), "per_patient": {p: {k: rep[p][k] for k in ("seizures", "detected", "false_alarms", "hours", "fa_per_hour", "median_latency_s")} for p in rep}} for m, rep in models.items()}
(R / "summary.json").write_text(json.dumps(summary, indent=1))

# Markdown table for the README
lines = ["| Patient | Hours | Seizures | " + " | ".join(f"{names[m]}: detected · FA/h · median delay" for m in models) + " |",
         "| --- | ---: | ---: | " + " | ".join("---" for _ in models) + " |"]
for p in patients:
    a = next(iter(models.values()))[p]
    cells = [f"{models[m][p]['detected']}/{models[m][p]['seizures']} · {models[m][p]['fa_per_hour']:.2f} · {models[m][p]['median_latency_s']:.0f} s" for m in models]
    lines.append(f"| {p} | {a['hours']:.0f} | {a['seizures']} | " + " | ".join(cells) + " |")
o = {m: summary[m]["overall"] for m in models}
first = next(iter(o.values()))
lines.append(f"| **All** | **{first['hours']:.0f}** | **{first['seizures']}** | " + " | ".join(
    f"**{o[m]['detected']}/{o[m]['seizures']} · {o[m]['fa_per_hour']:.2f} · {o[m]['median_latency_s']:.0f} s**" for m in models) + " |")
(R / "results_table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# Figure 1: false alarms per hour and detection delay by patient
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
x = np.arange(len(patients)); wdt = 0.38
for i, (m, rep) in enumerate(models.items()):
    c = BLUE if m == "svm" else RED
    ax[0].bar(x + (i - 0.5) * wdt, [rep[p]["fa_per_hour"] for p in patients], wdt, color=c, label=names[m])
    ax[1].bar(x + (i - 0.5) * wdt, [rep[p]["median_latency_s"] for p in patients], wdt, color=c, label=names[m])
for a_, t in zip(ax, ["False alarms per hour (lower is better)", "Median detection delay, s (lower is better)"]):
    a_.set_xticks(x, patients); a_.set_title(t, loc="left", fontsize=12, color=INK); a_.grid(axis="y", color=LINE); a_.set_axisbelow(True)
ax[0].legend(frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig(F / "results_by_patient.png", dpi=160); plt.close(fig)

# Figure 2: one held-out seizure, EEG plus detector score
rec_name, p = "chb01_03", "chb01"
rec = next(r for r in load_patient(Path("data/cache"), p) if r["name"] == rec_name)
s0, s1 = rec["seizures"][0]
t_lo, t_hi = s0 - 60, s1 + 60
ch = CHANNELS.index("FP1-F7")
sig = rec["signal"][ch].astype(np.float32); ts = np.arange(len(sig)) / 128
mask = (ts >= t_lo) & (ts <= t_hi)
fig, ax = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
ax[0].plot(ts[mask], sig[mask], color=INK, lw=0.5); ax[0].set_ylabel("FP1-F7 (µV)")
for m, rep in models.items():
    sc = np.array(rep[p]["traces"][rec_name]); tw = rec["starts"] / 128 + 2
    mm = (tw >= t_lo) & (tw <= t_hi)
    ax[1].plot(tw[mm], sc[mm], color=BLUE if m == "svm" else RED, lw=1.4, label=names[m])
ax[1].axhline(0, color=MUTE, lw=0.8, ls="--"); ax[1].set_ylabel("Detector score"); ax[1].set_xlabel("Time in recording (s)")
for a_ in ax:
    a_.axvspan(s0, s1, color=RED, alpha=0.08, lw=0)
ax[0].set_title(f"Held-out seizure {rec_name}: expert-marked seizure shaded; alarm when the score stays above 0 for 3 s", loc="left", fontsize=11, color=INK)
ax[1].legend(frameon=False, fontsize=10, loc="upper left")
fig.tight_layout(); fig.savefig(F / "example_detection.png", dpi=160); plt.close(fig)
print("figures written")
