"""Serve the browser demo and benchmark its current image on this machine."""

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from compare import (
    WEB, TimedPredictor, native_command, onnxruntime, parse_native_row, summarize,
)

RUNS = 3
WARMUP = 1
MAX_BYTES = 16 * 1024 * 1024
BENCHMARK_SLOT = Lock()
DEVICES = {"cpu": "cpu", "gpu": "cuda"}


def measure_python(image, device):
    provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    if provider not in onnxruntime.get_available_providers():
        raise RuntimeError(f"{provider} is unavailable")
    if device == "cuda" and hasattr(onnxruntime, "preload_dlls"):
        onnxruntime.preload_dlls()
    predictor = TimedPredictor(1, [provider])
    return [predictor.measure(image) for _ in range(WARMUP + RUNS)][WARMUP:]


def measure_rust(image, device):
    command = native_command(image, 1)
    if not command[0].is_file():
        raise RuntimeError("Build the Rust compare example first")
    completed = subprocess.run(
        command, input="\n" * (WARMUP + RUNS), capture_output=True, text=True,
        env={**os.environ, "CHESSIMG2POS_ONNX_DEVICE": device},
        timeout=90, check=True,
    )
    lines = completed.stdout.splitlines()[1 + WARMUP:]
    if len(lines) != RUNS:
        raise RuntimeError("Rust did not return all measurements")
    return [parse_native_row(line) for line in lines]


def benchmark(image, selection="both"):
    results = {}
    fens = set()
    for name, measure in (("py", measure_python), ("rs", measure_rust)):
        for label, device in DEVICES.items():
            if selection != "both" and selection != label:
                continue
            key = f"{name}-{label}"
            try:
                rows = measure(image, device)
                results[key] = summarize(rows)
                fens.update(fen for _, _, fen in rows)
            except Exception as error:
                details = getattr(error, "stderr", None) or str(error)
                print(f"{key}: {details}", flush=True)
                results[key] = {"unavailable": True}
    return {"results": results, "differentFen": len(fens) > 1}


class PreviewHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def send_json(self, status, result):
        payload = json.dumps(result).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != "/api/benchmark":
            self.send_error(404)
            return
        port = self.server.server_port
        host = self.headers.get("Host")
        if host not in {f"127.0.0.1:{port}", f"localhost:{port}"} or (
            self.headers.get("Origin") != f"http://{host}"
            or self.headers.get("X-Chess-Preview") != "benchmark"
        ):
            self.send_error(403)
            return
        selection = parse_qs(url.query, keep_blank_values=True).get("device", ["both"])
        if len(selection) != 1 or selection[0] not in {"cpu", "gpu", "both"}:
            self.send_json(400, {"error": "device"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES:
            self.send_json(413, {"error": "size"})
            return
        with TemporaryDirectory(prefix="chess-preview-") as directory:
            image = Path(directory) / "upload"
            self.connection.settimeout(15)
            try:
                data = self.rfile.read(length)
                if len(data) != length:
                    raise ValueError("Incomplete image")
                image.write_bytes(data)
                with Image.open(image) as uploaded:
                    if uploaded.width * uploaded.height > 25_000_000:
                        self.send_json(413, {"error": "size"})
                        return
                    uploaded.verify()
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                self.send_json(422, {"error": "image"})
                return
            with BENCHMARK_SLOT:
                report = benchmark(image, selection[0])
            self.send_json(200, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), PreviewHandler) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
