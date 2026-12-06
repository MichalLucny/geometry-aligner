"""Launch the native alignment and comparison app."""

from argparse import ArgumentParser
from collections.abc import Sequence
from pathlib import Path
import sys


def main(argv: Sequence[str] | None = None) -> int:
    parser = ArgumentParser(description="Align point clouds or review a saved Geometry Aligner run.")
    parser.add_argument("--result-dir", type=Path, help="folder containing report.json")
    args = parser.parse_args(argv)
    try:
        from PySide6.QtWidgets import QApplication

        from .window import ComparisonWindow
    except ImportError as exc:
        print(f"Viewer dependencies are unavailable ({exc}). Install with: pip install -e \".[viewer]\"",
              file=sys.stderr)
        return 1

    app = QApplication([sys.argv[0]])
    window = ComparisonWindow()
    window.show()
    if args.result_dir is not None:
        window.open_run(args.result_dir)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
