"""Per-frame pipeline: detect -> track -> classify -> smooth -> metrics -> annotate.

Annotation (boxes / landmark mesh / privacy blur) is rendered server-side
into a JPEG so image & video uploads return a ready-to-display result.
For live webcam the browser draws overlays itself from the JSON boxes
(lower latency); the same JSON is produced either way.
"""
from __future__ import annotations

import base64
import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np

from . import config
from .classifier import EmotionClassifier
from .detector import FaceDetector
from .emotions import COLORS, EMOJI, TemporalSmoother, valence_arousal_engagement
from .tracking import Tracker

log = logging.getLogger("fer.pipeline")

PRIVACY_MODES = ("none", "face_blur", "background_blur")


class Pipeline:
    def __init__(self):
        self.detector = FaceDetector()
        self.classifier = EmotionClassifier()
        # One tracker + smoother per session key (image uploads use "oneshot").
        self._lock = threading.Lock()
        self._trackers: dict[str, Tracker] = {}
        self._smoothers: dict[str, TemporalSmoother] = {}

    # -- session-scoped state -------------------------------------------------
    def _state(self, key: str, window: int):
        if key not in self._trackers:
            self._trackers[key] = Tracker()
            self._smoothers[key] = TemporalSmoother(window)
        return self._trackers[key], self._smoothers[key]

    def reset_session(self, key: str) -> None:
        with self._lock:
            self._trackers.pop(key, None)
            self._smoothers.pop(key, None)

    # -- main entry ------------------------------------------------------------
    def analyse(self, img: np.ndarray, *, session_key: str = "oneshot",
                smoothing_window: int | None = None, privacy: str = "none",
                show_landmarks: bool = True, annotate: bool = True,
                track_faces: bool = True) -> dict:
        t0 = time.perf_counter()
        window = smoothing_window or config.DEFAULT_SMOOTHING_WINDOW
        with self._lock:
            tracker, smoother = self._state(session_key, window)
            detections = self.detector.detect(img)
            boxes = [(d.x, d.y, d.w, d.h) for d in detections]
            track_ids = tracker.update(boxes) if track_faces else list(range(1, len(boxes) + 1))

            faces = []
            for det, tid in zip(detections, track_ids):
                crop = img[det.y:det.y + det.h, det.x:det.x + det.w]
                if crop.size == 0:
                    continue
                raw = self.classifier.predict(crop)
                smooth = smoother.push(f"{session_key}:{tid}", raw) if track_faces else raw
                dominant = max(smooth, key=smooth.get)
                va = valence_arousal_engagement(smooth)
                faces.append({
                    "track_id": tid,
                    "bbox": {"x": det.x, "y": det.y, "width": det.w, "height": det.h},
                    "detection_score": round(float(det.score), 4),
                    "dominant_emotion": dominant,
                    "emotion_label": f"{EMOJI.get(dominant, '')} {dominant}".strip(),
                    "confidence": round(float(smooth[dominant]), 4),
                    "probabilities": {k: round(float(v), 4) for k, v in smooth.items()},
                    "raw_probabilities": {k: round(float(v), 4) for k, v in raw.items()},
                    **va,
                    "head_pose": det.head_pose,
                    "landmarks_count": det.landmarks_count,
                    "landmarks": det.landmarks if show_landmarks else [],
                })

        annotated = None
        if annotate:
            out = self._render(img, detections, faces, privacy=privacy, show_landmarks=show_landmarks)
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                annotated = base64.b64encode(buf.tobytes()).decode()
        return {
            "faces": faces,
            "face_count": len(faces),
            "image_size": {"width": int(img.shape[1]), "height": int(img.shape[0])},
            "annotated_image_jpeg_b64": annotated,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "model_backend": self.classifier.backend,
            "detector_backend": self.detector.backend,
            "landmarks_available": self.detector.landmarks_available,
            "privacy_mode": privacy,
        }

    # -- rendering -------------------------------------------------------------
    @staticmethod
    def _render(img, detections, faces, *, privacy, show_landmarks):
        out = img.copy()
        if privacy == "background_blur" and detections:
            blurred = cv2.GaussianBlur(out, (0, 0), 18)
            mask = np.zeros(out.shape[:2], dtype=np.uint8)
            for d in detections:
                pad = 12
                cv2.rectangle(mask, (max(0, d.x - pad), max(0, d.y - pad)),
                              (min(out.shape[1], d.x + d.w + pad), min(out.shape[0], d.y + d.h + pad)),
                              255, -1)
            mask = cv2.GaussianBlur(mask, (0, 0), 8)
            m = (mask.astype(np.float32) / 255.0)[..., None]
            out = (out.astype(np.float32) * m + blurred.astype(np.float32) * (1 - m)).astype(np.uint8)
        if privacy == "face_blur":
            for d in detections:
                roi = out[d.y:d.y + d.h, d.x:d.x + d.w]
                if roi.size:
                    small = cv2.resize(roi, (max(1, d.w // 14), max(1, d.h // 14)), interpolation=cv2.INTER_LINEAR)
                    out[d.y:d.y + d.h, d.x:d.x + d.w] = cv2.resize(small, (d.w, d.h), interpolation=cv2.INTER_NEAREST)

        face_by_track = {f["track_id"]: f for f in faces}
        for det in detections:
            # faces are in detection order; match by bbox position
            face = next((f for f in faces if f["bbox"]["x"] == det.x and f["bbox"]["y"] == det.y), None)
            label = f"#{face['track_id']} {face['dominant_emotion']} {face['confidence']:.0%}" if face else ""
            color = COLORS.get(face["dominant_emotion"], "#22c55e") if face else "#22c55e"
            rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))[::-1]  # hex -> BGR
            cv2.rectangle(out, (det.x, det.y), (det.x + det.w, det.y + det.h), rgb, 2)
            if label:
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                y0 = max(th + 6, det.y)
                cv2.rectangle(out, (det.x, y0 - th - 8), (det.x + tw + 8, y0), rgb, -1)
                cv2.putText(out, label, (det.x + 4, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 10), 2)
            if show_landmarks and det.landmarks:
                for (lx, ly) in det.landmarks:
                    cv2.circle(out, (int(lx), int(ly)), 1, (0, 255, 255), -1)
        return out
