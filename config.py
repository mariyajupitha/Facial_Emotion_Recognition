"""Central configuration (env-overridable)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # fer-app/
MODELS_DIR = Path(os.getenv("FER_MODELS_DIR", str(ROOT / "models")))
FRONTEND_DIR = Path(os.getenv("FER_FRONTEND_DIR", str(ROOT / "frontend")))

# Auto-downloaded model artefacts (see utils/download_models.py / app.downloader).
FER_MODEL_PATH = Path(os.getenv("FER_MODEL_PATH", str(MODELS_DIR / "emotion-ferplus-8.onnx")))
YUNET_MODEL_PATH = Path(os.getenv("YUNET_MODEL_PATH", str(MODELS_DIR / "face_detection_yunet_2023mar.onnx")))
# Only needed by the MediaPipe >=1.0 Tasks API path (legacy solutions API needs no file).
FACE_LANDMARKER_PATH = Path(os.getenv("FACE_LANDMARKER_PATH", str(MODELS_DIR / "face_landmarker.task")))

FER_URLS = [
    "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
    "https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx",
]
YUNET_URLS = [
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
]
FACE_LANDMARKER_URLS = [
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
]

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
# Comma-separated extra CORS origins; "*" is used when unset for local dev simplicity.
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]

MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(12 * 1024 * 1024)))   # 12 MB uploads
MAX_VIDEO_BYTES = int(os.getenv("MAX_VIDEO_BYTES", str(120 * 1024 * 1024)))  # 120 MB uploads
MAX_VIDEO_SAMPLE_FRAMES = int(os.getenv("MAX_VIDEO_SAMPLE_FRAMES", "90"))
DEFAULT_SMOOTHING_WINDOW = int(os.getenv("SMOOTHING_WINDOW", "7"))
FACE_SCORE_THRESHOLD = float(os.getenv("FACE_SCORE_THRESHOLD", "0.6"))
AUTO_DOWNLOAD_MODELS = os.getenv("AUTO_DOWNLOAD_MODELS", "1") not in ("0", "false", "False")
