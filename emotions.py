"""Emotion taxonomy, valence/arousal weights and temporal smoothing.

The 7-class output required by the spec is derived from the 8-class FER+
model. FER+ order: neutral, happiness, surprise, sadness, anger, disgust,
fear, contempt. `contempt` has no counterpart in the 7-class taxonomy, so
its probability mass is split evenly between `disgust` and `neutral`
(the two closest affective neighbours) and the vector is renormalised.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List

EMOTIONS: List[str] = ["happy", "sad", "angry", "surprise", "fear", "disgust", "neutral"]

# FER+ raw order -> 7-class mapping weights
FERPLUS_LABELS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
FERPLUS_TO_7 = {
    "neutral": {"neutral": 1.0},
    "happiness": {"happy": 1.0},
    "surprise": {"surprise": 1.0},
    "sadness": {"sad": 1.0},
    "anger": {"angry": 1.0},
    "disgust": {"disgust": 1.0},
    "fear": {"fear": 1.0},
    "contempt": {"disgust": 0.5, "neutral": 0.5},
}

# Russell's circumplex coordinates per emotion (valence/arousal in [-1, 1] / [0, 1]).
VALENCE = {"happy": 1.0, "surprise": 0.35, "neutral": 0.0, "fear": -0.45,
           "disgust": -0.60, "angry": -0.70, "sad": -0.85}
AROUSAL = {"surprise": 0.90, "angry": 0.85, "fear": 0.80, "happy": 0.60,
           "disgust": 0.50, "sad": 0.20, "neutral": 0.10}

EMOJI = {"happy": "🙂", "sad": "🙁", "angry": "😠", "surprise": "😮",
         "fear": "😨", "disgust": "🤢", "neutral": "😐"}
COLORS = {"happy": "#22c55e", "sad": "#3b82f6", "angry": "#ef4444", "surprise": "#f59e0b",
          "fear": "#a855f7", "disgust": "#84cc16", "neutral": "#94a3b8"}


def ferplus8_to_7(probs8) -> Dict[str, float]:
    """Map an 8-vector from FER+ onto the 7-class taxonomy."""
    out = {e: 0.0 for e in EMOTIONS}
    for label, p in zip(FERPLUS_LABELS, probs8):
        for target, w in FERPLUS_TO_7[label].items():
            out[target] += float(p) * w
    total = sum(out.values()) or 1.0
    return {k: v / total for k, v in out.items()}


def valence_arousal_engagement(probs: Dict[str, float]) -> Dict[str, float]:
    """Engagement = arousal energy + share of non-neutral affect."""
    valence = sum(probs.get(e, 0.0) * VALENCE[e] for e in EMOTIONS)
    arousal = sum(probs.get(e, 0.0) * AROUSAL[e] for e in EMOTIONS)
    engagement = max(0.0, min(1.0, 0.7 * arousal + 0.3 * (1.0 - probs.get("neutral", 0.0))))
    return {"valence": round(float(valence), 4), "arousal": round(float(arousal), 4),
            "engagement": round(float(engagement), 4)}


class TemporalSmoother:
    """Sliding-window moving average over probability vectors, per track.

    Prevents frame-to-frame flicker in a live stream: each track keeps the
    last `window` raw predictions and returns their element-wise mean.
    """

    def __init__(self, window: int = 7):
        self.window = max(1, window)
        self._history: Dict[str, Deque[Dict[str, float]]] = {}

    def push(self, track_key: str, probs: Dict[str, float]) -> Dict[str, float]:
        if track_key not in self._history:
            self._history[track_key] = deque(maxlen=self.window)
        hist = self._history[track_key]
        hist.append(dict(probs))
        n = len(hist)
        return {e: sum(h.get(e, 0.0) for h in hist) / n for e in EMOTIONS}

    def reset(self, track_key: str | None = None) -> None:
        if track_key is None:
            self._history.clear()
        else:
            self._history.pop(track_key, None)
