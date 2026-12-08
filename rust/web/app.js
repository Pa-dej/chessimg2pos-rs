import init, {
  board_size, classifier_input, decode_logits, expand_fen, locator_size,
  locator_tensor, refine_region,
} from "./pkg/chessimg2pos_web.js";

const get = id => document.getElementById(id);
const modelBase = new URLSearchParams(location.search).get("models") || "models/";
const glyph = {k:"♚", q:"♛", r:"♜", b:"♝", n:"♞", p:"♟"};
const cpuEngine = globalThis.ort;
const vendorUrl = new URL("./vendor/", import.meta.url).href;
let last, side = "w", currentRead = 0, cpuBackend;
let queue = Promise.resolve();

async function openBackend(engine, provider, label) {
  engine.env.wasm.wasmPaths = vendorUrl;
  engine.env.wasm.numThreads = globalThis.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const sessions = await Promise.allSettled(["board", "locator"].map(model =>
    engine.InferenceSession.create(modelBase + model + ".onnx", {executionProviders: [provider]})
  ));
  const failure = sessions.find(result => result.status === "rejected");
  if (failure) {
    await Promise.allSettled(sessions.filter(result => result.status === "fulfilled")
      .map(result => result.value.release()));
    throw failure.reason;
  }
  return {engine, label, board: sessions[0].value, locator: sessions[1].value};
}

function wasmBackend() {
  return cpuBackend ??= openBackend(cpuEngine, "wasm", "WASM (CPU)");
}

let ready = (async () => {
  try {
    await init();
    let backend;
    if (navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
        if (adapter && !(adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter)) {
          const gpuEngine = await import("./vendor/ort.webgpu.min.mjs");
          gpuEngine.env.webgpu.adapter = adapter;
          backend = await openBackend(gpuEngine, "webgpu", "WebGPU");
        }
      } catch (error) {
        console.warn("WebGPU initialization failed", error);
      }
    }
    backend ??= await wasmBackend();
    get("status").textContent = `Ready · ${backend.label}`;
    return backend;
  } catch (error) {
    get("status").textContent = "Could not load models: " + error.message;
    return false;
  }
})();

function tensor(engine, data, size) {
  return new engine.Tensor("float32", data, [1, 3, size, size]);
}

function pixelBytes(imageData) {
  return new Uint8Array(imageData.data.buffer, imageData.data.byteOffset, imageData.data.length);
}

async function locateOnce(backend, context, [left, top, width, height]) {
  const region = pixelBytes(context.getImageData(left, top, width, height));
  const input = tensor(backend.engine, locator_tensor(region, width, height), locator_size());
  const output = await backend.locator.run({image: input});
  const scale = Math.max(width, height);
  const values = Array.from(output.box.data, value => Math.fround(value * scale));
  const corners = values.length === 4
    ? [values[0], values[1], values[2], values[1], values[2], values[3], values[0], values[3]]
    : values;
  if (corners.length !== 8) throw new Error("Unexpected locator model output shape.");
  return Float64Array.from(corners, (value, axis) => value + (axis % 2 ? top : left));
}

async function recognize(backend, image) {
  const start = performance.now();
  const canvas = document.createElement("canvas");
  const width = canvas.width = image.naturalWidth;
  const height = canvas.height = image.naturalHeight;
  const context = canvas.getContext("2d", {alpha: false, willReadFrequently: true});
  context.drawImage(image, 0, 0);
  const rough = await locateOnce(backend, context, [0, 0, width, height]);
  const quad = await locateOnce(backend, context, refine_region(width, height, rough));
  const pixels = pixelBytes(context.getImageData(0, 0, width, height));
  const board = classifier_input(pixels, width, height, quad);
  let input;
  try {
    const fen = board.arcade_placement();
    if (fen) {
      const prediction = {
        fen, orientation: "white", legality_changes: 0,
        board_corners: Array.from({length: 4}, (_, index) => [quad[index * 2], quad[index * 2 + 1]]),
      };
      return {prediction, image, ms: performance.now() - start, backend: `${backend.label} locator · ArcadeGames textures`};
    }
    input = tensor(backend.engine, board.tensor(), board_size());
  } finally {
    board.free();
  }
  const result = await backend.board.run({board: input});
  const prediction = JSON.parse(decode_logits(result.squares.data, result.orientation.data, quad));
  return {prediction, image, ms: performance.now() - start, backend: backend.label};
}

function schedule(image, read) {
  queue = queue.then(() => run(image, read));
}

async function run(image, read) {
  try {
    const backend = await ready;
    if (!backend || read !== currentRead) return;
    get("status").textContent = `Reading board · ${backend.label}`;
    let result;
    try {
      result = await recognize(backend, image);
    } catch (error) {
      if (backend.engine === cpuEngine) throw error;
      console.warn("WebGPU inference failed", error);
      ready = wasmBackend();
      await Promise.allSettled([backend.board.release(), backend.locator.release()]);
      const cpu = await ready;
      if (read !== currentRead) return;
      get("status").textContent = `Reading board · ${cpu.label}`;
      result = await recognize(cpu, image);
    }
    if (read !== currentRead) return;
    if (backend.engine !== cpuEngine && result.backend === backend.label && needsCpuCheck(result.prediction)) {
      get("status").textContent = "Checking recognition · WASM (CPU)";
      result = await recognize(await wasmBackend(), image);
    }
    if (read !== currentRead) return;
    if (uncertain(result.prediction)) {
      get("out").hidden = true;
      get("status").textContent = "Could not recognize this position reliably.";
      return;
    }
    last = result;
    show();
  } catch (error) {
    if (read === currentRead) get("status").textContent = "Could not read the board: " + error.message;
  }
}

function uncertain(prediction) {
  return prediction.legality_changes >= 4 && !(prediction.confidence >= 0.3);
}

function needsCpuCheck(prediction) {
  const white = prediction.fen.match(/[KQRBNP]/g) ?? [];
  const black = prediction.fen.match(/[kqrbnp]/g) ?? [];
  return uncertain(prediction) || white.length > 16 || black.length > 16
    || white.filter(piece => piece === "K").length > 1 || black.filter(piece => piece === "k").length > 1;
}

function show() {
  const {prediction, image, ms, backend} = last;
  const fen = prediction.fen + " " + side + " - - 0 1";
  get("fen").textContent = fen;
  get("lichess").href = "https://lichess.org/analysis/" + fen.replaceAll(" ", "_");
  const bottom = prediction.orientation === "black" ? "Black" : "White";
  const changes = prediction.legality_changes;
  const corrections = changes ? ` · ${changes} ${changes === 1 ? "correction" : "corrections"}` : "";
  const confidence = prediction.confidence === undefined ? "" : ` · confidence ${(100 * prediction.confidence).toFixed(1)}%`;
  get("meta").textContent = `Bottom side: ${bottom}${confidence} · ${ms.toFixed(0)} ms · ${backend}${corrections}`;
  const board = get("board");
  board.replaceChildren();
  expand_fen(prediction.fen).split("/").forEach((row, rank) => {
    [...row].forEach((piece, file) => {
      const cell = document.createElement("div");
      cell.className = (rank + file) % 2 ? "d" : "l";
      if (piece !== "1") {
        cell.textContent = glyph[piece.toLowerCase()];
        cell.classList.add(piece === piece.toUpperCase() ? "w" : "b");
      }
      board.appendChild(cell);
    });
  });
  const view = get("view");
  view.width = image.naturalWidth;
  view.height = image.naturalHeight;
  const context = view.getContext("2d");
  context.drawImage(image, 0, 0);
  context.strokeStyle = "#e0218a";
  context.lineWidth = Math.max(2, view.width / 200);
  const [first, ...rest] = prediction.board_corners;
  context.beginPath();
  context.moveTo(...first);
  rest.forEach(point => context.lineTo(...point));
  context.closePath();
  context.stroke();
  get("out").hidden = false;
  get("status").textContent = "";
}

function loadFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  const read = ++currentRead;
  const image = new Image();
  const url = URL.createObjectURL(file);
  image.onload = () => {
    URL.revokeObjectURL(url);
    schedule(image, read);
  };
  image.onerror = () => {
    URL.revokeObjectURL(url);
    if (read === currentRead) get("status").textContent = "Could not open the image.";
  };
  image.src = url;
}

const drop = get("drop");
drop.onclick = () => get("file").click();
drop.onkeydown = event => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    get("file").click();
  }
};
get("file").onchange = event => loadFile(event.target.files[0]);
drop.ondragover = event => {
  event.preventDefault();
  drop.classList.add("over");
};
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = event => {
  event.preventDefault();
  drop.classList.remove("over");
  loadFile(event.dataTransfer.files[0]);
};
window.addEventListener("paste", event => {
  const item = [...event.clipboardData.items].find(item => item.type.startsWith("image/"));
  if (item) loadFile(item.getAsFile());
});
get("copy").onclick = () => navigator.clipboard.writeText(get("fen").textContent);
get("turn").onclick = () => {
  side = side === "w" ? "b" : "w";
  get("turn").textContent = side === "w" ? "White to move" : "Black to move";
  if (last) show();
};

get("compare-try").onclick = () => {
  const image = new Image();
  const read = ++currentRead;
  image.onload = () => schedule(image, read);
  image.onerror = () => {
    if (read === currentRead) get("status").textContent = "Could not open the sample screenshot.";
  };
  image.src = new URL("./compare.png", import.meta.url).href;
  drop.scrollIntoView({block: "start"});
};

async function showComparison() {
  const status = get("compare-status");
  try {
    const response = await fetch(new URL("./compare.json", import.meta.url));
    if (!response.ok) throw new Error("Benchmark results unavailable");
    const report = await response.json();
    const {python, rust, cpu, runs, warmup, onnxRuntime, threads = 1} = report;
    const maximum = Math.max(python.ms, rust.ms);
    for (const [name, result] of Object.entries({python, rust})) {
      get(`compare-${name}-time`).textContent = `${result.ms.toFixed(1)} ms`;
      get(`compare-${name}-ort`).textContent = `ORT ${onnxRuntime}`;
      get(`compare-${name}-breakdown`).textContent = `ONNX calls ${result.modelMs.toFixed(2)} ms · Outside ONNX calls ${result.pipelineMs.toFixed(2)} ms`;
      const bar = get(`compare-${name}-bar`);
      bar.max = maximum;
      bar.value = result.ms;
    }
    const faster = python.ms < rust.ms ? "Python" : "Native Rust";
    const ratio = maximum / Math.min(python.ms, rust.ms);
    get("compare-summary").textContent = ratio < 1.01
      ? "Similar latency · Same FEN"
      : `${faster} was ${ratio.toFixed(2)}× as fast · Same FEN`;
    get("compare-method").textContent = `${cpu} · ${threads} CPU ${threads === 1 ? "thread" : "threads"} per ONNX session. Median of ${runs} runs per implementation after ${warmup} warm-ups. Same screenshot, models and ONNX Runtime revision. Includes image decoding through FEN generation. Excludes model loading.`;
    status.hidden = true;
    get("compare-data").hidden = false;
    showAcceleration(report);
  } catch {
    status.textContent = "Benchmark results are unavailable.";
  }
}

async function showAcceleration(cpu) {
  try {
    const response = await fetch(new URL("./compare-cuda.json", import.meta.url));
    if (!response.ok) return;
    const cuda = await response.json();
    if (!cuda.gpu || cuda.fen !== cpu.fen || cuda.onnxRuntime !== cpu.onnxRuntime) return;
    get("compare-gpu-title").textContent = `CUDA on ${cuda.gpu}`;
    for (const name of ["python", "rust"]) {
      const speedup = cpu[name].ms / cuda[name].ms;
      get(`compare-${name}-cuda`).textContent = `${cuda[name].ms.toFixed(1)} ms · ${speedup.toFixed(2)}× CPU speed`;
    }
    get("compare-gpu-method").textContent = `Native benchmark · Median of ${cuda.runs} runs after ${cuda.warmup} warm-ups · Same FEN`;
    get("compare-accelerator").hidden = false;
  } catch {
    return;
  }
}

showComparison();
