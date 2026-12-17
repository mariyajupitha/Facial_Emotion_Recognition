"""Create a local test image: try the FER+ sample face, else a synthetic gradient.

Usage: python utils/make_test_image.py [output.jpg]
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

SAMPLE_URL = "https://s3.amazonaws.com/model-server/inputs/ferplus-input.jpg"


def main(out: str = "sample_face.jpg") -> int:
    path = Path(out)
    try:
        req = urllib.request.Request(SAMPLE_URL, headers={"User-Agent": "fer-app/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as fh:
            fh.write(r.read())
        print(f"downloaded sample face -> {path} ({path.stat().st_size} bytes)")
    except Exception as exc:
        import cv2
        import numpy as np
        img = np.tile(np.linspace(60, 200, 480, dtype=np.uint8)[None, :, None], (480, 1, 3))
        cv2.imwrite(str(path), img)
        print(f"offline fallback gradient -> {path} (download failed: {exc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "sample_face.jpg"))
