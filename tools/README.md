# Tools

## edfcheck: EEG input validator (OCaml)

Checks EDF recordings before they enter the SeizureGuard pipeline, so a bad file fails loudly instead of quietly producing wrong windows. It uses only the OCaml standard library.

| Check | Level |
|---|---|
| Header parses; header size matches the signal count | error |
| File size matches header × records (catches truncated downloads) | error |
| All 18 montage channels present (`FP1-F7` … `CZ-PZ`) | error |
| Montage channels sampled at 256 Hz (`--rate` to change) | error |
| Valid physical and digital calibration ranges | error |
| A lead flat for more than 5 s (`--max-flat`), e.g. electrode off | warning |
| More than 1% of samples at the amplifier limits (clipping) | warning |
| Duplicate channel labels (CHB-MIT repeats `T8-P8`) | info |

Exit code: 0 if every file is usable, 1 if any file has an error, 2 for bad usage.

### Build and run

```bash
sudo apt install ocaml ocaml-dune          # or: opam install dune
cd tools/edfcheck
dune build
dune test                            # 10 tests on synthetic EDF files
./_build/default/bin/main.exe -v ../../data/raw/chb01/*.edf
./_build/default/bin/main.exe --json ../../data/raw/*/*.edf > edf_report.jsonl
./_build/default/bin/main.exe --quick ../../data/raw/*/*.edf   # header checks only, no signal scan
```

### Results on this dataset

```
164 files, 187.6 h of EEG: 164 passed, 0 with warnings, 0 failed
```

A copy of `chb01_03.edf` cut to 20 MB is rejected:

```
[FAIL] cut.edf  (23 ch, 1:00:00)
       x file size     file is truncated: 20000000 bytes, header implies 42399744 (1902.2 records missing)
```

The full signal scan reads every sample (7.7 GB in about 4 minutes, mostly disk). `--quick` checks all 164 headers in under 0.1 s.

### Layout

```
edfcheck/
  src/edf.ml       EDF header parser and record reader
  src/checks.ml    validation rules and thresholds
  src/report.ml    text and JSON output
  bin/main.ml      command-line interface
  test/            synthetic-file tests
```

> TODO(Gaurang): replace or extend with your own validator.
