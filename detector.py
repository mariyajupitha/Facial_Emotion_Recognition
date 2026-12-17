"""Face detection (YuNet ONNX -> Haar fallback) + MediaPipe Face Mesh landmarks.

* Detector: OpenCV YuNet gives multi-face boxes + scores fast on CPU.
  Haar cascade (bundled with OpenCV) is the offline fallback.
* Landmarks: MediaPipe FaceMesh static-image mode returns up to 468 3D
  landmarks. It is optional at runtime: if the `mediapipe` wheel is not
  installed for this interpreter, detection/emotion still work and
  `landmarks_available` is reported honestly in /api/health.
* Head pose: solvePnP on 6 canonical FaceMesh anchors when landmarks exist.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from . import config

log = logging.getLogger("fer.detector")

try:  # optional dependency
    import mediapipe as mp  # type: ignore
    _MEDIAPIPE_VERSION = getattr(mp, "__version__", "unknown")
except Exception as exc:  # pragma: no cover - depends on environment
    mp = None  # type: ignore
    _MEDIAPIPE_VERSION = None
    log.info("mediapipe not available (%s); landmarks disabled, detection still active", exc)

# MediaPipe FaceMesh anchor indices for head pose (nose, chin, temples, mouth corners)
_POSE_POINTS = [1, 152, 234, 454, 61, 291]
# Canonical 3D face model in a right-handed frame: +X image-right, +Y down, +Z into the face.
# Signs verified against live landmark geometry (33/61/234 sit image-left of the nose, etc.).
_POSE_3D = np.array([
    (0.0, 0.0, 0.0),        # 1   nose tip
    (0.0, 58.0, 10.0),      # 152 chin
    (-66.0, -14.0, 14.0),   # 234 temple (image-left)
    (66.0, -14.0, 14.0),    # 454 temple (image-right)
    (-30.0, 14.0, 6.0),     # 61  mouth corner (image-left)
    (30.0, 14.0, 6.0)],     # 291 mouth corner (image-right)
    dtype=np.float64)


@dataclass
class FaceDetection:
    x: int
    y: int
    w: int
    h: int
    score: float
    landmarks: List[Tuple[float, float]] = field(default_factory=list)  # pixel coords
    landmarks_count: int = 0
    head_pose: Optional[dict] = None


def _head_pose(landmarks_px: List[Tuple[float, float]], w_img: int, h_img: int) -> Optional[dict]:
    if len(landmarks_px) < 468:
        return None
    try:
        img_pts = np.array([landmarks_px[i] for i in _POSE_POINTS], dtype=np.float64)
        focal = float(w_img)
        cam = np.array([[focal, 0, w_img / 2], [0, focal, h_img / 2], [0, 0, 1]], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(_POSE_3D, img_pts, cam, np.zeros(4), flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        rmat, _ = cv2.Rodrigues(rvec)
        # Single-axis extraction from the model->camera rotation (frontal ≈ 0°):
        # yaw = rotation about camera Y, pitch about X, roll about Z.
        yaw = float(np.degrees(np.arctan2(rmat[0, 2], rmat[2, 2])))
        pitch = float(np.degrees(np.arctan2(rmat[2, 1], rmat[1, 1])))
        roll = float(np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0])))
        return {"pitch": round(pitch, 2), "yaw": round(yaw, 2), "roll": round(roll, 2)}
    except Exception:
        return None


class FaceDetector:
    def __init__(self):
        self._yunet = None
        self._haar = None
        self._mesh = None
        if config.YUNET_MODEL_PATH.exists():
            try:
                self._yunet = cv2.FaceDetectorYN.create(str(config.YUNET_MODEL_PATH), "", (320, 320),
                                                        config.FACE_SCORE_THRESHOLD, 0.3, 5000)
                log.info("YuNet detector loaded")
            except Exception as exc:
                log.warning("YuNet load failed (%s); falling back to Haar", exc)
        if self._yunet is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._haar = cv2.CascadeClassifier(cascade_path)
        self._mesh = None        # legacy solutions FaceMesh (mediapipe <1.0)
        self._landmarker = None  # tasks FaceLandmarker (mediapipe >=1.0)
        if mp is not None:
            self._init_landmarks()

    def _init_landmarks(self) -> None:
        # Preferred: legacy solutions API (bundled model, 468 landmarks).
        try:
            self._mesh = mp.solutions.face_mesh.FaceMesh(  # type: ignore[attr-defined]
                static_image_mode=True, max_num_faces=10,
                refine_landmarks=True, min_detection_confidence=0.5)
            log.info("MediaPipe FaceMesh (legacy) ready")
            return
        except Exception:
            self._mesh = None
        # MediaPipe >= 1.0: Tasks FaceLandmarker with downloadable .task bundle.
        try:
            from mediapipe.tasks import python as mp_python  # type: ignore
            from mediapipe.tasks.python import vision as mp_vision  # type: ignore
            if not config.FACE_LANDMARKER_PATH.exists():
                log.info("face_landmarker.task not downloaded; landmarks disabled")
                return
            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(config.FACE_LANDMARKER_PATH)),
                running_mode=mp_vision.RunningMode.IMAGE, num_faces=10)
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            log.info("MediaPipe FaceLandmarker (tasks) ready")
        except Exception as exc:
            log.warning("MediaPipe landmark init failed: %s", exc)
            self._landmarker = None

    @property
    def backend(self) -> str:
        return "yunet" if self._yunet is not None else "haar"

    @property
    def landmarks_available(self) -> bool:
        return self._mesh is not None or self._landmarker is not None

    @property
    def mediapipe_version(self):
        return _MEDIAPIPE_VERSION

    def detect(self, img_bgr: np.ndarray) -> List[FaceDetection]:
        h, w = img_bgr.shape[:2]
        boxes: List[FaceDetection] = []
        if self._yunet is not None:
            try:
                self._yunet.setInputSize((w, h))
                _, faces = self._yunet.detect(img_bgr)
                if faces is not None:
                    for f in faces:
                        x, y, fw, fh = int(f[0]), int(f[1]), int(f[2]), int(f[3])
                        boxes.append(FaceDetection(x, y, fw, fh, float(f[14])))
            except Exception as exc:
                log.warning("YuNet detect failed: %s", exc)
        elif self._haar is not None:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            for (x, y, fw, fh) in self._haar.detectMultiScale(gray, 1.1, 5, minSize=(40, 40)):
                boxes.append(FaceDetection(int(x), int(y), int(fw), int(fh), 0.9))

        # Clip to frame bounds, drop degenerate boxes.
        clean = []
        for b in boxes:
            x0, y0 = max(0, b.x), max(0, b.y)
            x1, y1 = min(w, b.x + b.w), min(h, b.y + b.h)
            if x1 - x0 >= 24 and y1 - y0 >= 24:
                b.x, b.y, b.w, b.h = x0, y0, x1 - x0, y1 - y0
                clean.append(b)
        boxes = clean

        if (self._mesh is not None or self._landmarker is not None) and boxes:
            self._attach_landmarks(img_bgr, boxes)
        return boxes

    def _mesh_points(self, img_bgr: np.ndarray, w: int, h: int) -> List[List[Tuple[float, float]]]:
        """All faces' landmark point lists (pixel coords), whichever API is active."""
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if self._mesh is not None:
            result = self._mesh.process(rgb)
            if not result.multi_face_landmarks:
                return []
            return [[(lm.x * w, lm.y * h) for lm in fl.landmark] for fl in result.multi_face_landmarks]
        # Tasks API
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)  # type: ignore[union-attr]
        result = self._landmarker.detect(image)
        if not result.face_landmarks:
            return []
        return [[(lm.x * w, lm.y * h) for lm in fl] for fl in result.face_landmarks]

    def _attach_landmarks(self, img_bgr: np.ndarray, boxes: List[FaceDetection]) -> None:
        h, w = img_bgr.shape[:2]
        try:
            all_pts = self._mesh_points(img_bgr, w, h)
        except Exception as exc:
            log.warning("landmark detection failed: %s", exc)
            return
        used: set[int] = set()
        for pts in all_pts:
            # Canonical mesh is the first 468 points; refined models append iris points.
            pts = pts[:468]
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            best, best_d = None, 1e18
            for i, b in enumerate(boxes):
                if i in used:
                    continue
                d = abs(cx - (b.x + b.w / 2)) + abs(cy - (b.y + b.h / 2))
                if d < best_d:
                    best, best_d = i, d
            if best is not None:
                used.add(best)
                boxes[best].landmarks = [(round(float(x), 1), round(float(y), 1)) for x, y in pts]
                boxes[best].landmarks_count = len(pts)
                boxes[best].head_pose = _head_pose(pts, w, h)
