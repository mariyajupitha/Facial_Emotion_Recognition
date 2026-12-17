"""Model artefact downloading (first-run auto-download, never hard-fails)."""
from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

from . import config

log = logging.getLogger("fer.downloader")


def _download(urls: list[str], dest: Path, label: str) -> bool:
    if dest.exists() and dest.stat().st_size > 10_000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for url in urls:
        try:
            log.info("Downloading %s from %s", label, url)
            req = urllib.request.Request(url, headers={"User-Agent": "fer-app/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
                while chunk := resp.read(1024 * 256):
                    fh.write(chunk)
            if tmp.stat().st_size > 10_000:
                tmp.replace(dest)
                log.info("%s ready: %s (%.1f MB)", label, dest, dest.stat().st_size / 1e6)
                return True
        except Exception as exc:  # keep trying next mirror, app must still boot
            log.warning("Download of %s from %s failed: %s", label, url, exc)
    tmp.unlink(missing_ok=True)
    return False


def ensure_models() -> dict:
    """Download missing weights. Returns availability flags; failures degrade gracefully."""
    fer_ok = _download(config.FER_URLS, config.FER_MODEL_PATH, "FER+ emotion model")
    yunet_ok = _download(config.YUNET_URLS, config.YUNET_MODEL_PATH, "YuNet face detector")
    landmarker_ok = _download(config.FACE_LANDMARKER_URLS, config.FACE_LANDMARKER_PATH, "MediaPipe FaceLandmarker (tasks API)")
    return {"fer_model": fer_ok, "yunet_model": yunet_ok, "face_landmarker": landmarker_ok}
