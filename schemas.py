"""Pydantic request/response schemas (also drives the OpenAPI docs)."""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class FrameRequest(BaseModel):
    """One webcam frame as base64 JPEG (data-URL prefix tolerated)."""
    image_base64: str
    session_id: Optional[str] = None
    privacy_mode: str = Field(default="none", pattern="^(none|face_blur|background_blur)$")
    show_landmarks: bool = True
    smoothing_window: Optional[int] = Field(default=None, ge=1, le=30)
    reset_tracking: bool = False
    annotate: bool = False  # True when privacy blur must be rendered server-side


class SessionCreate(BaseModel):
    label: str = ""


class FaceResult(BaseModel):
    track_id: int
    bbox: Dict[str, int]
    detection_score: float
    dominant_emotion: str
    emotion_label: str
    confidence: float
    probabilities: Dict[str, float]
    raw_probabilities: Dict[str, float]
    valence: float
    arousal: float
    engagement: float
    head_pose: Optional[Dict[str, float]] = None
    landmarks_count: int = 0
    landmarks: List = []


class AnalysisResponse(BaseModel):
    faces: List[FaceResult]
    face_count: int
    image_size: Dict[str, int]
    annotated_image_jpeg_b64: Optional[str] = None
    latency_ms: float
    model_backend: str
    detector_backend: str
    landmarks_available: bool
    privacy_mode: str
    session_id: Optional[str] = None
