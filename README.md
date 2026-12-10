# SeizureGuard

[![tests](https://github.com/gkarpe2204/seizureguard/actions/workflows/tests.yml/badge.svg)](https://github.com/gkarpe2204/seizureguard/actions/workflows/tests.yml) ![license: MIT](https://img.shields.io/badge/license-MIT-blue)

Real-time seizure detection from scalp EEG, built to run on small edge devices inside a wearable. This repository holds the detection pipeline, evaluated end to end on the public **CHB-MIT Scalp EEG Database**.

![Held-out seizure with detector scores](docs/example_detection.png)

## Results

Patient-specific detection on 5 CHB-MIT patients: **188 hours of continuous EEG and 31 expert-marked seizures**, every hour scored by a model that never saw it.

| | SVM on EEG features | Temporal CNN on raw EEG |
| --- | ---: | ---: |
| Seizures detected | **31 / 31 (100%)** | **31 / 31 (100%)** |
| False alarms per hour | **0.57** | 0.91 |
| Median detection delay | 3 s | 3 s |
| Mean detection delay | 5.1 s | **4.5 s** |
| Compute per 1 s decision (CPU) | 0.9 ms, streaming end to end | 0.11 ms, ONNX model only |
| Model size | — | 9.7k parameters, 44 KB ONNX |

Per patient (detected · false alarms per hour · median delay):

| Patient | Hours | Seizures | SVM | Temporal CNN |
| --- | ---: | ---: | --- | --- |
| chb01 | 41 | 7 | 7/7 · 0.37 · 4 s | 7/7 · 0.25 · 4 s |
| chb03 | 38 | 7 | 7/7 · 0.61 · 3 s | 7/7 · 0.34 · 3 s |
| chb05 | 39 | 5 | 5/5 · 0.00 · 8 s | 5/5 · 0.05 · 5 s |
| chb08 | 20 | 5 | 5/5 · 2.55 · 8 s | 5/5 · 6.05 · 3 s |
| chb10 | 50 | 7 | 7/7 · 0.34 · 3 s | 7/7 · 0.48 · 3 s |

![False alarms and delay by patient](docs/results_by_patient.png)

The SVM is the better default: same sensitivity with fewer false alarms. The CNN detects slightly sooner and is the model meant for the Jetson. Patient chb08, whose seizures run up to three minutes, accounts for most false alarms for both models.

## How it works

1. **Preprocess.** 18 bipolar channels (10-20 double-banana montage), 0.5–40 Hz band-pass, 60 Hz notch, downsampled from 256 to 128 Hz.
2. **Window.** A decision every second on the last 2 seconds of EEG. A window is labelled seizure if at least half of it falls inside an expert-marked seizure.
3. **Detect.** Either an RBF **SVM** on 8 features per channel (line length, variance, relative power in five bands, total power), or a **temporal CNN**: four depthwise-separable dilated convolution blocks on the raw window.
4. **Alarm.** An alarm fires only after **3 consecutive positive seconds**, the main guard against false alarms. The rule was fixed before evaluation, not tuned on test data.
5. **Score events, not windows.** A seizure counts as detected if an alarm is active during it. Delay is measured from the expert-marked onset. Any alarm episode outside a seizure is a false alarm.

### Evaluation protocol
Patient-specific cross-validation. Each fold holds out one seizure recording plus an even share of that patient's seizure-free recordings, trains on the rest, then replays the held-out hours second by second. Across folds every recording is tested exactly once, so false alarms per hour are measured on the patient's full 20–50 hours, not on a balanced sample.

### Input validation (OCaml)
Before a recording enters the pipeline, `tools/edfcheck` checks it: header integrity, truncated files, all 18 montage channels present, 256 Hz sampling, calibration ranges, flat (disconnected) leads and amplifier clipping. All 164 recordings used here pass. A file cut short is rejected with the number of missing seconds.

### Real-time check
`scripts/stream_demo.py` replays a held-out recording through `StreamingDetector`, which uses causal filters with carried state (no look-ahead, as on a device). On `chb01_03` the alarm fires **7 s after onset** with no false alarms in the hour, at **0.86 ms per 1 s step** (median, p95 1.3 ms) on a 2-core cloud CPU.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/download_chbmit.py                  # ~7.7 GB from PhysioNet, 5 patients
(cd tools/edfcheck && dune build) && tools/edfcheck/_build/default/bin/main.exe data/raw/*/*.edf
python scripts/build_cache.py                      # filtering, windows, features (~3 min)
python scripts/run_cv.py --model svm               # ~1 min
python scripts/run_cv.py --model cnn               # ~35 min on 2 CPU cores
python scripts/make_figures.py                     # tables and figures in results/ and docs/
python scripts/stream_demo.py --patient chb01 --record chb01_03
python scripts/export_onnx.py --patient chb01      # ONNX model + CPU latency
pytest
```

Run commands from the repository root with `PYTHONPATH=.` (or `pip install -e .`).

## Repository layout

```
seizureguard/
  chbmit.py       CHB-MIT summary parsing and EDF reading
  preprocess.py   band-pass, notch, downsampling
  windows.py      2 s windows and labels
  features.py     line length, variance, band powers
  models.py       SVM detector and TemporalCNN
  postprocess.py  alarm rule and event-level scoring
  data.py         cached recordings and cross-validation folds
  realtime.py     causal streaming detector
scripts/          download, cache, cross-validation, figures, streaming demo, ONNX export
results/          summary.json, results_table.md, ONNX model and latency
docs/             figures
hardware/         Jetson and PYNQ-Z2 notes
tools/edfcheck/   OCaml EDF validator (dune project, tests included)
tests/            unit tests
```

## Limitations

- **Patient-specific.** Each model is trained on the same patient's other recordings, the standard CHB-MIT setting. Detecting seizures in a new, unseen patient is a harder problem not tested here.
- **5 of the 24 cases.** Results on the remaining CHB-MIT cases will vary, and some are known to be harder.
- **Offline filtering.** Cross-validation uses zero-phase filters. The streaming detector uses causal filters and was checked on one recording, not the full set.
- **CPU timing, not device timing.** Latency was measured on a cloud CPU. Jetson and FPGA numbers belong in `hardware/`.
- **Not a medical device.** For research and education only.

## Data

CHB-MIT Scalp EEG Database, Children's Hospital Boston and MIT, distributed by [PhysioNet](https://physionet.org/content/chbmit/1.0.0/) under the Open Data Commons Attribution License v1.0. Please cite:

- Shoeb, A. *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment.* PhD thesis, MIT, 2009.
- Goldberger, A. et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23), 2000.

Raw data is not included in this repository; `scripts/download_chbmit.py` fetches it.

## About

SeizureGuard is a wearable design: EEG electrodes in everyday headwear, light sensors that warn about flashing lights, and alerts to emergency contacts with location when a seizure is detected. NVIDIA-sponsored (hardware and technical guidance). Presented at the 2026 NJAM Trainee Research Symposium.

Gaurang Karpe · [LinkedIn](https://www.linkedin.com/in/gaurangkarpe)

## License

MIT. Device firmware and hardware designs are kept in a separate private repository.
