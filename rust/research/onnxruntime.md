# ONNX Runtime for the Rust port

Use the `ort` crate for native ONNX inference. Version `2.0.0-rc.11` targets ONNX Runtime 1.23. The default features download native binaries. The `load-dynamic` feature lets CI supply a known runtime without a build-time download. [Crate manifest](https://docs.rs/crate/ort/2.0.0-rc.11/source/Cargo.toml) · [Rust API](https://docs.rs/ort/2.0.0-rc.11/ort/)

The first Python baseline imported the 1.19.2 runtime. For numeric comparisons, use the same CPU runtime version on both sides.

Keep the existing `board.onnx` and optional `locator.onnx`. Load each session once. Pass named, contiguous float32 inputs in NCHW order. Use `board` at 256 × 256 and `image` at 320 × 320.

Check each output's shape and type, then decode it. Preserve batch order, the two locator passes, and the full-image fallback when the weights directory has no locator. [Session API](https://docs.rs/ort/2.0.0-rc.11/ort/session/struct.Session.html) · [Python ONNX predictor](../../python/src/chessimg2pos/v2/onnx_predictor.py)

Use a fixture with named outputs to catch model wiring errors. Use the released weights to compare FEN, orientation, confidence and corners on sample images. Match FEN and orientation exactly. Measure float differences before setting a tolerance. Run on CPU first because provider selection and graph optimizations can change rounding. [Execution providers](https://github.com/pykeio/ort/blob/main/docs/content/perf/execution-providers.mdx) · [Python prediction tests](../../python/tests/test_v2.py)

## Browser

Keep ONNX Runtime Web as the browser inference engine. Compile the Rust image and FEN logic to WebAssembly through `wasm-bindgen`. Pass byte and float arrays across a small boundary for image input, prepared tensors and model outputs. The existing page can keep browser event handlers and model loading. This preserves client-side inference and the release models. [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) · [Numeric arrays in wasm-bindgen](https://wasm-bindgen.github.io/wasm-bindgen/reference/types/number-slices.html) · [Original web demo](../../python/web/index.html)

Pin and serve the JavaScript and runtime Wasm files from the same version. A simple static server can use the single-thread fallback. ONNX Runtime Web enables Wasm threads only when the browser supports them and the page has cross-origin isolation. Compare the browser port to the original page independently because the page uses Canvas sampling and its own perspective code. [Runtime settings](https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html) · [Original web demo](../../python/web/index.html)
