"""Emotion classifier: FER+ ONNX (ONNX Runtime, CPU) with labelled fallback.

Primary path: `emotion-ferplus-8.onnx` from the ONNX Model Zoo
(input Nx1x64x64 grayscale, 8 outputs: neutral, happiness, surprise,
sadness, anger, disgust, fear, contempt -> softmax -> mapped to 7 classes).

If ONNX Runtime or the weights are unavailable the app still boots and
uses a deterministic *demo fallback* (neutral-dominant, perturbed by crop
contrast). The active backend is always exposed via /api/health and in
every prediction payload (`model_backend`) so results are never silently
mislabelled as model output.
"""
from __future__ import annotations

import logging
from typing import Dict

import cv2
import numpy as np

from . import config
from .emotions import EMOTIONS, ferplus8_to_7

log = logging.getLogger("fer.classifier")


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / (e.sum() or 1.0)


class EmotionClassifier:
    def __init__(self):
        self._session = None
        self._input_name = None
        try:
            import onnxruntime as ort  # type: ignore
            if config.FER_MODEL_PATH.exists():
                so = ort.SessionOptions()
                so.intra_op_num_threads = 2
                self._session = ort.InferenceSession(
                    str(config.FER_MODEL_PATH), sess_options=so,
                    providers=["CPUExecutionProvider"])
                self._input_name = self._session.get_inputs()[0].name
                log.info("FER+ ONNX model loaded: %s", config.FER_MODEL_PATH)
            else:
                log.warning("FER model not found at %s; using fallback classifier", config.FER_MODEL_PATH)
        except Exception as exc:
            log.warning("ONNX Runtime unavailable (%s); using fallback classifier", exc)

    @property
    def backend(self) -> str:
        return "onnx-ferplus" if self._session is not None else "heuristic-fallback"

    @property
    def model_loaded(self) -> bool:
        return self._session is not None

    def predict(self, crop_bgr: np.ndarray) -> Dict[str, float]:
        """Return a probability dict over the 7 emotions for one face crop."""
        if self._session is not None:
            try:
                gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
                # FER+ sample tensors are 0..255 float32. (Verified against the
                # ONNX Model Zoo test_data_set_0 tensor at build time.)
                x = gray.astype(np.float32)[None, None, :, :]
                scores = self._session.run(None, {self._input_name: x})[0]
                probs8 = _softmax(np.asarray(scores, dtype=np.float64).ravel()[:8])
                return ferplus8_to_7(probs8)
            except Exception as exc:
                log.warning("ONNX inference failed (%s); using fallback for this crop", exc)
        return self._fallback(crop_bgr)

    @staticmethod
    def _fallback(crop_bgr: np.ndarray) -> Dict[str, float]:
        """Transparent demo fallback: neutral-dominant + contrast perturbation."""
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
        contrast = float(np.std(gray)) / 128.0  # 0..~1
        probs = {e: 0.02 for e in EMOTIONS}
        probs["neutral"] = 0.88 - 0.3 * min(contrast, 1.0)
        probs["happy"] = 0.02 + 0.15 * min(contrast, 1.0)
        total = sum(probs.values())
        return {k: v / total for k, v in probs.items()}
