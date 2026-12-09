# chessimg2pos — Chess Image to FEN in Rust

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/mdicio/chessimg2pos/blob/master/LICENCE)

Convert a chessboard screenshot, diagram or photo into a FEN position with the Rust CLI or the browser demo. The browser runs recognition locally with Rust WebAssembly and ONNX Runtime Web. The Python implementation in `python/` serves as the reference for comparison.

[Run the web demo](#run-the-web-demo) · [Compare Python and Rust](#compare-python-and-rust)

### Features

- 🖼️ **Image → FEN** in one call, for whole screenshots too: the board is found for you
- 📱 **Phone photos**: the four board corners are located and the board is straightened
- 🔄 **Orientation**: detects when Black is at the bottom and still returns standard FEN
- ♟️ **Legality step**: fixes impossible results (two white kings, pawns on the back rank), but only on squares the model was unsure about
- 🎯 **Confidence** per board and the board's location in the image
- ⚡ ONNX Runtime inference on CPU or CUDA
- 🌐 **Browser demo** that runs fully client-side

---

## 🎯 Accuracy

The table reports the original model evaluation. Exact-board accuracy is the share of images where all 64 squares are right. The positions in every suite were held out of training.

| suite | images | **chessimg2pos** | [tsoj/Chess_diagram_to_FEN](https://github.com/tsoj/Chess_diagram_to_FEN) | fenshot | chessimg2pos 0.1.x |
|---|---:|---:|---:|---:|---:|
| lichess renders, all themes and piece sets | 1000 | **100.0** | 95.4 | 94.0 | 43.5 |
| chess.com renders | 301 | **100.0** | 100.0 | 100.0 | – |
| mixed styles (highlights, arrows, coordinates, JPEG) | 1000 | **99.0** | 86.2 | 61.9 | – |
| board inside a screenshot | 500 | **98.8** | 86.8 | 76.6 | – |
| book diagrams | 300 | **97.7** | 86.7 | 37.0 | – |
| hand-collected legacy boards | 100 | **100.0** | 97.0 | 47.0 | – |
| phone photo of a screen or printed diagram | 400 | **98.0** | 55.0 | 2.0 | – |

How the suites were made, so you can judge the numbers:

- The lichess, mixed-style, screenshot, book and photo suites are rendered by our own data pipeline. The model was trained on the same pipeline, using different positions. Other tools never saw these exact styles.
- The photo suite is simulated: perspective, lighting, moiré, blur and noise over flat 2D boards. Photos of physical 3D sets are not supported yet.
- A board counts as correct if it matches the truth from either side. The model also detects when Black is at the bottom: 86–100% of the time, depending on the suite (book diagrams are hardest).
- "chessimg2pos 0.1.x" is the old tile-by-tile model, replaced in 0.2.0.

---

## 🖼️ Sample result

<div align="center">

#### 📷 Input:
<img src="https://github.com/mdicio/chessimg2pos/blob/master/images/chess_image.png?raw=true" width=240 />

#### 🎯 Predicted FEN:
`8/8/8/4p1K1/2k1P3/8/8/8`

</div>

---

## 🧠 How it works

1. **Locator** (ResNet-18): finds the board's four corners in the image, in two passes (rough on the whole image, then refined on a crop).
2. **Board reader** (ConvNeXt-tiny + transformer): the board is cropped, or perspective-corrected for photos, to 256×256. The backbone's 8×8 feature map puts one cell on each square. A transformer then lets every square see the whole board (piece set, colours, which side is at the bottom) before classifying it into 13 classes, and predicts the orientation.
3. **Legality step**: at most one king per side, no pawns on the back ranks, at most 8 pawns and 16 pieces per side. Squares predicted with probability ≥ 0.97 are never changed, so unusual but genuine diagrams survive. A missing king is never invented.

## Rust CLI

The Rust CLI runs the release models with ONNX Runtime. Set `ORT_DYLIB_PATH` to the ONNX Runtime 1.23 shared library before running inference or checking an export.

Install the `chessimg2pos` command from crates.io with `cargo install rchessimg2pos --locked`.

To run it from this checkout:

```bash
cargo run --release --bin chessimg2pos -- --weights web/models images/chess_image.png
```

For native CUDA inference, set `CHESSIMG2POS_ONNX_DEVICE=cuda` before starting the Rust CLI. Point `ORT_DYLIB_PATH` at the GPU build of ONNX Runtime. Make the compatible CUDA and cuDNN libraries available to ONNX Runtime. An explicit CUDA request reports an error if the provider cannot initialize. See the [ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements).

For CPU inference, set `CHESSIMG2POS_ONNX_DEVICE=cpu` and optionally `CHESSIMG2POS_ONNX_THREADS` before loading the models. The benchmark on the Core i5-10400 used six threads per CPU session.

## Rust training and export

Training and export use LibTorch 2.6. Set `LIBTORCH` to its installation directory and add its `lib` directory to the runtime library search path. To build against an existing PyTorch 2.6 installation, set `LIBTORCH_USE_PYTORCH=1` instead.

```bash
cargo run --release --features training --bin chessimg2pos-train -- --sampler manifest:/path/to/dataset --out runs/v2
cargo run --release --features export --bin chessimg2pos-export-onnx -- runs/v2/final.zip --out web/models --check images
```

Resume training with `--resume runs/v2/last.zip` to restore the model, optimizer and step. Python `.pt` checkpoints can supply model weights for a fresh schedule or ONNX export.
Manifest sampling runs in Rust. Legacy sampler factories still run in a Python child process.

## Run the web demo

Run the following commands from the repository root with Rust and Cargo installed. If `wasm-bindgen --version` already reports `0.2.105`, skip the installation command.

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.105 --locked
cargo build --locked --manifest-path web/Cargo.toml --release --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir web/pkg web/target/wasm32-unknown-unknown/release/chessimg2pos_web.wasm
```

Download [board.onnx](https://github.com/Pa-dej/chessimg2pos-rs/releases/download/models-v2-duolingo/board.onnx) and [locator.onnx](https://github.com/Pa-dej/chessimg2pos-rs/releases/download/models-v2-duolingo/locator.onnx) into `web/models/`. The expected SHA-256 digests are in [web/models/SHA256SUMS](web/models/SHA256SUMS).

The [original ONNX release archive](https://github.com/mdicio/chessimg2pos/releases/download/v0.2.0/chessimg2pos-v2-onnx.zip) supplies the base weights for training.

Start a local HTTP server. With Node.js and npm installed, you can use [http-server](https://github.com/http-party/http-server).

```bash
npx --yes http-server@14.1.1 web -a 127.0.0.1 -p 8000 -c-1
```

Keep the server running and open [http://127.0.0.1:8000/](http://127.0.0.1:8000/). Click **Try example** to check that the board appears and the FEN starts with `8/8/8/4p1K1/2k1P3/8/8/8`. You can also choose, drop or paste your own screenshot. The result shows whether recognition ran on WebGPU or CPU WebAssembly.

The preview shows the board in the same orientation as the input image. The exported FEN always uses the standard White-view square order.

On flat dark screenshots, the recognizer uses the visible checkerboard lines to refine the model's crop. This also helps when the edge of a rank is clipped by the screenshot.

### Duolingo chess pieces

The original release weights can confuse Duolingo pieces, especially on small screenshots. To adapt the model, use a folder containing the 12 transparent PNGs named `white-king.png`, `black-rook.png`, and so on. The script trains a square classifier on rendered positions at several resolutions. Training includes dark palettes, move markers, changes in piece contrast, and the skew and lighting variation of photos. The exported ONNX uses the adapted classifier when the board matches the Duolingo style and the original classifier for other styles.

On recognized dark Duolingo boards, the model also checks piece colors against their brightness when it finds two clearly separated groups of figures.

```powershell
python -m pip install numpy Pillow requests torch onnx onnxruntime
python finetune_duolingo.py "C:\path\to\sprites" --base "C:\path\to\original\board.onnx" --output web/models/board.onnx
```

Keep the original `locator.onnx` next to the base model for validation and in `web/models/` for the demo. The browser, Python and Rust can all load the adapted weights from `web/models/`. Reload the browser after replacing the model. For GPU training and validation, use CUDA builds of PyTorch and ONNX Runtime and pass `--cuda`.

## Compare Python and Rust

To enable the timing chart, stop the static server and start the local comparison server on the same port. Use Python 3.10 or later in a virtual environment. For CPU comparison, install the following dependencies.

```bash
python -m pip install numpy Pillow requests onnxruntime==1.23.2
cargo build --locked --release --no-default-features --features onnx --example compare
```

On Windows, the comparison uses the DLL from the active Python environment by default. To override it on Windows or to select the shared library on another platform, set `ORT_DYLIB_PATH` to the absolute path of the matching ONNX Runtime 1.23.2 library.

For GPU comparison on Windows, install `"onnxruntime-gpu[cuda,cudnn]==1.23.2"` in place of `onnxruntime`. These extras supply the CUDA and cuDNN libraries to the Python environment. If you use an existing CUDA installation, make its libraries available to both runtimes. See the [ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements).

Run `python preview.py` from the virtual environment.

Reload [http://127.0.0.1:8000/](http://127.0.0.1:8000/) and select an image. Choose **CPU**, **GPU**, or **Both** to run Python and Rust on the selected hardware. The chart shows the median of three runs after one warm-up per mode, from decoding the image through generating FEN. GPU rows show **Unavailable** on a CPU-only setup. If port 8000 is occupied, pass `--port 8001` to `preview.py` and open the URL it prints.

### Troubleshoot Windows benchmarks

Check the terminal running `preview.py` when a row shows **Unavailable**.

- If Rust reports an older ONNX Runtime such as 1.17.1, point `ORT_DYLIB_PATH` at the absolute path to the compatible DLL.
- If the CUDA provider fails with `LoadLibrary` error 126, check that the preview process can find CUDA 12 and cuDNN 9. When those libraries are installed separately, prepend their directories to `PATH` in the same PowerShell session that starts the preview.

```powershell
# Replace these paths with the directories on your machine.
$env:ORT_DYLIB_PATH = "C:\path\to\onnxruntime-gpu\lib\onnxruntime.dll"
$env:PATH = "C:\path\to\cuda\bin;C:\path\to\cudnn\bin;$env:PATH"
python preview.py --port 8001
```

### Regenerate the bundled benchmark reports

The benchmark below regenerates the JSON reports for the bundled screenshot. The Python and native ONNX Runtime builds must use the same source revision.

```bash
python compare.py --cpu "CPU name" --threads 6
python compare.py --cpu "CPU name" --gpu "GPU name" --output web/compare-cuda.json
```

## 🙏 Acknowledgements

The first versions of this project built on:

- [linrock/chessboard-recognizer](https://github.com/linrock/chessboard-recognizer), the original TensorFlow implementation and its chess image data
- [tensorflow_chessbot](https://github.com/Elucidation/tensorflow_chessbot) by [Elucidation](https://github.com/Elucidation)

Major thanks to these creators — this project wouldn’t exist without their work.
