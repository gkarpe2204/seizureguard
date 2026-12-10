# Hardware

> TODO(Gaurang): add the Jetson and PYNQ-Z2 deployment files and measured on-device numbers.

## NVIDIA Jetson AGX Orin
1. `python scripts/export_onnx.py --patient chb01` writes `results/seizureguard_cnn.onnx`.
2. `trtexec --onnx=seizureguard_cnn.onnx --saveEngine=seizureguard.plan --fp16`
3. Measure end-to-end latency from the last EEG sample to the alarm, and power draw.

## PYNQ-Z2 FPGA
The SVM features are sums, absolute differences and FFT bins (`seizureguard/features.py`), which map
directly to fixed-point hardware. Planned: band-pass filter and line length in Verilog, streamed to the ARM core.

## Wearable design
EEG electrodes around the inside band of everyday headwear, light sensors at several angles for a
360° view of flashing lights, and a small enclosure at the back holding the compute module.
