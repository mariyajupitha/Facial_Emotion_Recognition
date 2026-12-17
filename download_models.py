"""Download FER+ / YuNet weights into models/ (also auto-run on server startup).

Usage:  python utils/download_models.py [--force]
        python -m utils.download_models
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.downloader import ensure_models  # noqa: E402
from app import config  # noqa: E402


def main() -> int:
    if "--force" in sys.argv:
        for p in (config.FER_MODEL_PATH, config.YUNET_MODEL_PATH):
            p.unlink(missing_ok=True)
    status = ensure_models()
    for name, ok in status.items():
        print(f"{name}: {'OK' if ok else 'FAILED (fallback will be used)'}")
    print("FER model :", config.FER_MODEL_PATH)
    print("YuNet     :", config.YUNET_MODEL_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
