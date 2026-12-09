"""Regenerate the browser comparison with the bundled sample and local models."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from time import perf_counter

import onnxruntime


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
IMAGE = WEB / "compare.png"
MODELS = WEB / "models"
WARMUP = 8
RUNS = 40
sys.path.insert(0, str(ROOT / "python" / "src"))

from chessimg2pos.v2.onnx_predictor import OnnxPredictorV2


class TimedSession:
    def __init__(self, path, threads, providers):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = onnxruntime.InferenceSession(str(path), options, providers=providers)
        if self.session.get_providers()[0] != providers[0]:
            raise RuntimeError(f"ONNX Runtime could not initialize {providers[0]}")
        self.session.disable_fallback()
        self.elapsed = 0.0

    def run(self, *args):
        start = perf_counter()
        result = self.session.run(*args)
        self.elapsed += perf_counter() - start
        return result


class TimedPredictor(OnnxPredictorV2):
    def __init__(self, threads, providers):
        self.board = TimedSession(MODELS / "board.onnx", threads, providers)
        self.loc = TimedSession(MODELS / "locator.onnx", threads, providers)
        self.legality = True

    def measure(self, image=IMAGE):
        self.board.elapsed = self.loc.elapsed = 0.0
        start = perf_counter()
        result = self.predict(str(image))
        elapsed = perf_counter() - start
        return elapsed * 1_000, (self.board.elapsed + self.loc.elapsed) * 1_000, result["fen"]


def measure_native(process):
    process.stdin.write("\n")
    process.stdin.flush()
    row = process.stdout.readline()
    if not row:
        raise SystemExit("The native benchmark stopped before returning a measurement")
    return parse_native_row(row)


def parse_native_row(row):
    total, model, fen = row.rstrip("\n").split("\t")
    return float(total), float(model), fen


def native_command(image, threads):
    executable = "compare.exe" if os.name == "nt" else "compare"
    return [ROOT / "target" / "release" / "examples" / executable, MODELS, image, str(threads)]


def native_environment(device):
    env = {**os.environ, "CHESSIMG2POS_ONNX_DEVICE": device}
    if os.name == "nt":
        package = Path(onnxruntime.__file__).resolve().parent
        bundled = package / "capi" / "onnxruntime.dll"
        if not env.get("ORT_DYLIB_PATH") and bundled.is_file():
            env["ORT_DYLIB_PATH"] = str(bundled)
        if device == "cuda":
            # Python's preloaded DLLs are not inherited by the Rust subprocess.
            cuda_dirs = sorted((package.parent / "nvidia").glob("*/bin"))
            if cuda_dirs:
                env["PATH"] = os.pathsep.join([*map(str, cuda_dirs), env.get("PATH", "")])
    return env


def summarize(rows):
    return {
        "ms": round(median(total for total, _, _ in rows), 2),
        "modelMs": round(median(model for _, model, _ in rows), 2),
        "pipelineMs": round(median(total - model for total, model, _ in rows), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", required=True, help="CPU name displayed in the comparison")
    parser.add_argument("--gpu", help="GPU name, enables the CUDA execution provider")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--output", type=Path, default=WEB / "compare.json")
    args = parser.parse_args()
    if args.threads < 1 or args.runs < 1:
        parser.error("--threads and --runs must be positive")
    providers = ["CPUExecutionProvider"]
    if args.gpu:
        onnxruntime.preload_dlls()
        providers.insert(0, "CUDAExecutionProvider")
    predictor = TimedPredictor(args.threads, providers)
    with subprocess.Popen(
        native_command(IMAGE, args.threads),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        env=native_environment("cuda" if args.gpu else "cpu"),
    ) as native:
        native_info = native.stdout.readline()
        python_info = onnxruntime.get_build_info()
        commit = r"git-commit-id=([0-9a-f]+)"
        native_commit = re.search(commit, native_info)
        python_commit = re.search(commit, python_info)
        if not native_commit or not python_commit or native_commit[1] != python_commit[1]:
            raise SystemExit(f"ONNX Runtime revisions must match.\nPython: {python_info}\nRust: {native_info}")
        native_rows, python_rows = [], []
        for index in range(WARMUP + args.runs):
            if index % 2:
                rust = measure_native(native)
                python = predictor.measure()
            else:
                python = predictor.measure()
                rust = measure_native(native)
            if index >= WARMUP:
                native_rows.append(rust)
                python_rows.append(python)
        native.stdin.close()
        if native.wait() != 0:
            raise SystemExit("The native benchmark failed")

    fens = {fen for _, _, fen in native_rows + python_rows}
    if len(fens) != 1:
        raise SystemExit(f"The predictors returned different FEN results: {sorted(fens)}")
    report = {
        "cpu": args.cpu,
        "gpu": args.gpu,
        "threads": args.threads,
        "runs": args.runs,
        "warmup": WARMUP,
        "fen": fens.pop(),
        "onnxRuntime": onnxruntime.__version__,
        "python": summarize(python_rows),
        "rust": summarize(native_rows),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
