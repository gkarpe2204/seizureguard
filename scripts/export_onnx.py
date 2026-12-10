"""Train the CNN on one patient's recordings, export it to ONNX and time inference.

Usage: python scripts/export_onnx.py --patient chb01 --out results/seizureguard_cnn.onnx
On a Jetson: trtexec --onnx=seizureguard_cnn.onnx --saveEngine=seizureguard.plan --fp16
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from seizureguard.data import load_patient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--patient", default="chb01")
    ap.add_argument("--out", type=Path, default=Path("results/seizureguard_cnn.onnx"))
    a = ap.parse_args()
    import importlib.util
    spec = importlib.util.spec_from_file_location("cv", Path(__file__).with_name("run_cv.py"))
    cv = importlib.util.module_from_spec(spec); spec.loader.exec_module(cv)
    torch.set_num_threads(2)
    recs = load_patient(a.cache, a.patient)
    _, scale, model = cv.cnn_fold(recs, recs[:1])
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    dummy = torch.randn(1, 18, 256)
    a.out.parent.mkdir(exist_ok=True)
    torch.onnx.export(model, dummy, str(a.out), input_names=["eeg"], output_names=["logit"],
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(a.out), opts, providers=["CPUExecutionProvider"])
    x = (dummy.numpy())
    for _ in range(50):
        sess.run(None, {"eeg": x})
    t = []
    for _ in range(1000):
        t0 = time.perf_counter(); sess.run(None, {"eeg": x}); t.append((time.perf_counter() - t0) * 1000)
    with torch.no_grad():
        ref = model(dummy).numpy()
    diff = float(np.abs(sess.run(None, {"eeg": x})[0] - ref).max())
    info = {"parameters": params, "onnx_kb": round(a.out.stat().st_size / 1024, 1), "input_scale_uV": scale,
            "cpu_1thread_ms_p50": round(float(np.percentile(t, 50)), 3), "cpu_1thread_ms_p95": round(float(np.percentile(t, 95)), 3),
            "max_abs_diff_vs_pytorch": diff}
    print(json.dumps(info, indent=1))
    a.out.with_suffix(".json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
