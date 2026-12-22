"""Location for optional side calculations."""

from pathlib import Path
import sys


def output_file():
    folder = Path(__file__).resolve().parents[1] / "build" / "extras"
    folder.mkdir(exist_ok=True, parents=True)
    return folder / (Path(sys.argv[0]).stem + ".json")
