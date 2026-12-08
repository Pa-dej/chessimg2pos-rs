# Chessimg2pos Rust migration

Port the recognition CLI and library, training, ONNX export, benchmarks, and the browser demo. Keep the existing Python tree as the reference during replay.

| Area | State |
| --- | --- |
| FEN placement | PyO3 bridge and native callers share `fen-core`. Gate passes with 69/69 exact matches. Through PyO3, the benchmark measured a 1.3× geometric mean speedup and a 1.6× slowdown for `to_indices`. See the [generated port map](PORT_MAP.md). |
| Recognition | Native ONNX CLI returns the expected FEN for all three repository images. CLI replay through `rust/app` still uses Python. |
| Training and checkpoints | CPU training, native checkpoint save, and AdamW resume verified on a manifest fixture with ResNet-18. Changing the locator from 4 to 8 outputs restarts the schedule. CUDA parity and legacy optimizer import remain open. See [training research](research/torch.md). |
| ONNX export and quantization | Exported opset 17 from a Rust checkpoint and opset 13 from a Python `.pt` checkpoint. Both float32 exports matched all square argmax results on three images, with maximum square-logit error below `3e-6`. The INT8 opset 17 models ran a batch of two on ONNX Runtime 1.19.2. INT8 accuracy against the Python quantizer remains open. See [ONNX research](research/onnx.md). |
| Benchmark runner and adapters | Native adapter matched all three Python JSONL score records on a local suite. Third-party adapters still need replay. See [benchmark research](research/benchmark.md). |
| Browser demo | Chromium loaded the local ONNX Runtime assets and returned the same three positions as the native CLI. The original browser demo remains available as a reference. See [browser runtime notes](research/onnxruntime.md#browser). |

The recorded CLI suite passes 9/9 through the scaffold with a 100% Python fallback rate. The standalone Rust binaries can run independently. `app lift` reports 140 obligations without a recorded case and 6 families awaiting attestation.

[Decisions](DECISIONS.md) · [Terminology](GLOSSARY.md) · [CLI replay](app-cases/replay-report.md)
