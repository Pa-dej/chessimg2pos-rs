"""Run the original commands for migration replay."""

import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = ROOT / "python"
TOOLS = {
    "train": "train_v2.py",
    "export-onnx": "export_onnx.py",
    "benchmark": "benchmark/run.py",
}


def main():
    sys.path.insert(0, str(PYTHON_ROOT / "src"))
    if len(sys.argv) > 1 and sys.argv[1] in TOOLS:
        tool = TOOLS[sys.argv.pop(1)]
        runpy.run_path(str(PYTHON_ROOT / "tools" / tool), run_name="__main__")
        return

    from chessimg2pos.cli import main as predict

    raise SystemExit(predict())


if __name__ == "__main__":
    main()
