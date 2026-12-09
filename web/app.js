import init, {
  board_size, classifier_input, decode_logits, expand_fen, locator_size,
  locator_tensor, refine_region,
} from "./pkg/chessimg2pos_web.js";

const get = id => document.getElementById(id);
const modelBase = new URL(new URLSearchParams(location.search).get("models") || "./models/", import.meta.url);
if (!modelBase.pathname.endsWith("/")) modelBase.pathname += "/";
const pieces = {k: "king", q: "queen", r: "rook", b: "bishop", n: "knight", p: "pawn"};
const pieceNames = {k: "king", q: "queen", r: "rook", b: "bishop", n: "knight", p: "pawn"};
const cpuEngine = globalThis.ort;
const vendorUrl = new URL("./vendor/", import.meta.url).href;
let last, side = "w", currentRead = 0, cpuBackend;
let queue = Promise.resolve();
let benchmarkRequest;
let benchmarkFile;

async function openBackend(engine, provider, label) {
  engine.env.wasm.wasmPaths = vendorUrl;
  engine.env.wasm.numThreads = globalThis.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const sessions = await Promise.allSettled(["board", "locator"].map(model =>
    engine.InferenceSession.create(new URL(`${model}.onnx`, modelBase).href, {executionProviders: [provider]})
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
    get("status").classList.remove("is-working");
    get("status").textContent = `Ready · ${backend.label}`;
    return backend;
  } catch (error) {
    console.error(error);
    get("status").classList.remove("is-working");
    get("status").textContent = "Could not load the recognition models.";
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
  const located = await locateOnce(backend, context, refine_region(width, height, rough));
  const pixels = pixelBytes(context.getImageData(0, 0, width, height));
  const board = classifier_input(pixels, width, height, located);
  const quad = board.board_corners();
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

function schedule(image, file, read) {
  if (read !== currentRead) return;
  drawImage(image);
  queue = queue.then(async () => {
    await run(image, read);
    if (read === currentRead) {
      benchmarkFile = file;
      void benchmark();
    }
  });
}

async function run(image, read) {
  try {
    const backend = await ready;
    if (!backend || read !== currentRead) return;
    get("status").classList.add("is-working");
    get("status").textContent = `Recognizing board · ${backend.label}`;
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
      get("status").textContent = `Recognizing board · ${cpu.label}`;
      result = await recognize(cpu, image);
    }
    if (read !== currentRead) return;
    if (backend.engine !== cpuEngine && result.backend === backend.label && needsCpuCheck(result.prediction)) {
      get("status").textContent = "Checking position · WASM (CPU)";
      result = await recognize(await wasmBackend(), image);
    }
    if (read !== currentRead) return;
    if (uncertain(result.prediction)) {
      get("out").hidden = true;
      get("status").textContent = "Could not recognize the position reliably.";
      return;
    }
    last = result;
    show();
  } catch (error) {
    console.error(error);
    if (read === currentRead) get("status").textContent = "Could not recognize the board.";
  } finally {
    if (read === currentRead) get("status").classList.remove("is-working");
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

function showFen() {
  const fen = last.prediction.fen + " " + side + " - - 0 1";
  get("fen").value = fen;
  get("lichess").href = "https://lichess.org/analysis/" + fen.replaceAll(" ", "_");
}

function show() {
  const {prediction, image, ms, backend} = last;
  showFen();
  const bottom = prediction.orientation === "black" ? "Black" : "White";
  const changes = prediction.legality_changes;
  const corrections = changes ? ` · square corrections: ${changes}` : "";
  const confidence = prediction.confidence === undefined ? "" : ` · confidence ${(100 * prediction.confidence).toFixed(1)}%`;
  get("meta").textContent = `${bottom} at the bottom${confidence} · ${ms.toFixed(0)} ms · ${backend}${corrections}`;
  const placement = prediction.fen_as_drawn ?? prediction.fen;
  renderBoard(expand_fen(placement).replaceAll("/", ""), prediction.orientation);
  drawImage(image, prediction.board_corners);
  get("out").hidden = false;
  get("position-empty").hidden = true;
  get("status").textContent = "Position recognized";
}

function renderBoard(placement = "1".repeat(64), orientation = "white") {
  const blackAtBottom = orientation === "black";
  const cells = [...placement].map((piece, index) => {
    const cell = document.createElement("div");
    const rank = Math.floor(index / 8);
    const file = index % 8;
    cell.className = "cell " + ((rank + file) % 2 ? "d" : "l");
    const addCoordinate = (kind, text) => {
      const label = document.createElement("span");
      label.className = `coordinate ${kind}-label`;
      label.setAttribute("aria-hidden", "true");
      label.textContent = text;
      cell.appendChild(label);
    };
    const squareRank = blackAtBottom ? rank + 1 : 8 - rank;
    const squareFile = "abcdefgh"[blackAtBottom ? 7 - file : file];
    if (file === 0) addCoordinate("rank", squareRank);
    if (rank === 7) addCoordinate("file", squareFile);
    if (piece === "1") return cell;
    const type = piece.toLowerCase();
    const white = piece === piece.toUpperCase();
    const wrap = document.createElement("span");
    wrap.className = "piece-wrap";
    wrap.role = "img";
    wrap.ariaLabel = `${squareFile}${squareRank} · ${white ? "White" : "Black"} · ${pieceNames[type]}`;
    const icon = document.createElement("span");
    icon.className = white ? "piece white" : "piece";
    icon.style.setProperty("--piece", 'url("pieces/chess-' + pieces[type] + '.svg")');
    wrap.appendChild(icon);
    cell.appendChild(wrap);
    return cell;
  });
  get("board").replaceChildren(...cells);
}

function drawImage(image, corners) {
  const view = get("view");
  view.width = image.naturalWidth;
  view.height = image.naturalHeight;
  const context = view.getContext("2d");
  context.drawImage(image, 0, 0);
  if (corners) {
    const [first, ...rest] = corners;
    context.strokeStyle = "#d34516";
    context.lineWidth = Math.max(2, view.width / 200);
    context.beginPath();
    context.moveTo(...first);
    rest.forEach(point => context.lineTo(...point));
    context.closePath();
    context.stroke();
  }
  view.hidden = false;
  get("image-empty").hidden = true;
}

function beginRead() {
  const read = ++currentRead;
  benchmarkRequest?.abort();
  benchmarkFile = undefined;
  last = undefined;
  get("out").hidden = true;
  get("fen").value = "";
  get("view").hidden = true;
  get("image-empty").hidden = false;
  get("position-empty").hidden = false;
  get("status").classList.add("is-working");
  get("status").textContent = "Opening image…";
  get("compare-status").textContent = "Waiting for image recognition…";
  renderBoard();
  renderChart();
  return read;
}

function loadFile(file, read) {
  if (!file || !file.type.startsWith("image/")) return;
  read ??= beginRead();
  const image = new Image();
  const url = URL.createObjectURL(file);
  image.onload = () => {
    URL.revokeObjectURL(url);
    schedule(image, file, read);
  };
  image.onerror = () => {
    URL.revokeObjectURL(url);
    if (read !== currentRead) return;
    get("status").classList.remove("is-working");
    get("status").textContent = "Could not open the image.";
    get("compare-status").textContent = "Choose another image.";
  };
  image.src = url;
}

get("drop").onclick = () => get("file").click();
get("file").onchange = event => {
  loadFile(event.target.files[0]);
  event.target.value = "";
};
window.addEventListener("dragover", event => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  document.body.classList.add("over");
});
window.addEventListener("dragleave", event => {
  if (!event.relatedTarget) document.body.classList.remove("over");
});
window.addEventListener("drop", event => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  document.body.classList.remove("over");
  loadFile(event.dataTransfer.files[0]);
});
window.addEventListener("paste", event => {
  const item = [...event.clipboardData.items].find(item => item.type.startsWith("image/"));
  if (item) loadFile(item.getAsFile());
});
get("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(get("fen").value);
    get("status").textContent = "FEN copied";
  } catch {
    get("fen").select();
    get("status").textContent = "FEN selected for copying";
  }
};
get("turn").onclick = () => {
  side = side === "w" ? "b" : "w";
  get("turn").textContent = side === "w" ? "White to move" : "Black to move";
  if (last) showFen();
};
function showCoordinates() {
  get("board").classList.toggle("show-coordinates", get("coordinates").checked);
}
get("coordinates").onchange = showCoordinates;

get("compare-try").onclick = async () => {
  const read = beginRead();
  try {
    const response = await fetch("./compare.png");
    if (!response.ok) throw new Error("Sample unavailable");
    const file = new Blob([await response.blob()], {type: "image/png"});
    if (read === currentRead) loadFile(file, read);
  } catch {
    if (read !== currentRead) return;
    get("status").classList.remove("is-working");
    get("status").textContent = "Could not open the example.";
    get("compare-status").textContent = "Choose another image.";
  }
};

const modes = {"py-cpu": "Py CPU", "py-gpu": "Py GPU", "rs-cpu": "Rs CPU", "rs-gpu": "Rs GPU"};
const timings = new Intl.NumberFormat("en", {maximumFractionDigits: 2});
const chartRows = Object.fromEntries(Object.entries(modes).map(([id, name]) => {
  const row = document.createElement("div");
  row.className = id.endsWith("gpu") ? "gpu" : "cpu";
  const label = document.createElement("dt");
  label.textContent = name;
  const time = document.createElement("strong");
  label.appendChild(time);
  const track = document.createElement("dd");
  track.className = "track";
  track.setAttribute("aria-hidden", "true");
  const bar = document.createElement("div");
  bar.className = "bar";
  track.appendChild(bar);
  row.append(label, track);
  get("chart").appendChild(row);
  return [id, {row, time, bar}];
}));

let benchmarkDevice = get("device-picker").querySelector("input:checked").value;
get("device-picker").onchange = event => {
  benchmarkDevice = event.target.value;
  if (benchmarkFile) void benchmark();
  else renderChart();
};

function renderChart(results = {}, pending = false) {
  get("compare-status").classList.toggle("is-working", pending);
  const maximum = Math.max(0, ...Object.values(results).map(result => result.ms ?? 0));
  for (const [mode, {row, time, bar}] of Object.entries(chartRows)) {
    row.hidden = benchmarkDevice !== "both" && !mode.endsWith(benchmarkDevice);
    const result = results[mode];
    time.textContent = result?.unavailable ? "Unavailable"
      : result ? `${timings.format(result.ms)} ms` : pending ? "Measuring…" : "—";
    const fill = maximum && result?.ms ? 100 * result.ms / maximum : 0;
    bar.style.transform = `translateX(${fill - 100}%)`;
  }
}

async function benchmark() {
  benchmarkRequest?.abort();
  const request = benchmarkRequest = new AbortController();
  const status = get("compare-status");
  status.textContent = "Measuring processing time…";
  renderChart({}, true);
  try {
    const response = await fetch(`./api/benchmark?device=${benchmarkDevice}`, {
      method: "POST",
      body: benchmarkFile,
      headers: {"X-Chess-Preview": "benchmark"},
      signal: request.signal,
    });
    if (request.signal.aborted) return;
    if (response.status === 413 || response.status === 422) {
      renderChart();
      status.textContent = response.status === 413
        ? "Use an image up to 16 MB and 25 megapixels."
        : "The benchmark could not open this image.";
      return;
    }
    if (!response.ok) throw new Error("Benchmark unavailable");
    const {results, differentFen} = await response.json();
    if (request.signal.aborted) return;
    renderChart(results);
    const unavailable = Object.values(results).some(result => result.unavailable);
    status.textContent = [
      unavailable ? "See the server log for unavailable modes." : "Measured from image decoding through FEN generation.",
      differentFen ? "The runs returned different positions." : "",
    ].filter(Boolean).join(" ");
  } catch {
    if (request.signal.aborted) return;
    renderChart();
    status.textContent = "Start the benchmark server with preview.py.";
  }
}

const theme = get("theme");
function setTheme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  theme.setAttribute("aria-pressed", String(dark));
}
setTheme(localStorage.getItem("preview-theme") === "dark");
theme.onclick = () => {
  const dark = document.documentElement.dataset.theme !== "dark";
  setTheme(dark);
  localStorage.setItem("preview-theme", dark ? "dark" : "light");
};
renderBoard();
showCoordinates();
renderChart();
