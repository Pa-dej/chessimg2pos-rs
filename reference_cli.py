"""Run the original predict command for migration replay."""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTHON_ROOT = ROOT / "python"


def main():
    sys.path.insert(0, str(PYTHON_ROOT / "src"))
    from chessimg2pos.cli import main as predict

    raise SystemExit(predict())


if __name__ == "__main__":
    main()
