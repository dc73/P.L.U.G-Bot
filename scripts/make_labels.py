"""Write the EAN-13 bottle labels used by the Isaac scene builder."""

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.barcode import PILLS, render_label  # noqa: E402


def main() -> None:
    out = ROOT / "assets/pill-station/build/labels"
    out.mkdir(parents=True, exist_ok=True)
    for letter, pill in PILLS.items():
        path = out / f"label-{letter}.png"
        if not cv2.imwrite(str(path), render_label(letter)):
            raise RuntimeError(f"Could not write {path}")
        print(f"{path.relative_to(ROOT)} {pill['ean13']} {pill['name']} {pill['dose']}")


if __name__ == "__main__":
    main()
