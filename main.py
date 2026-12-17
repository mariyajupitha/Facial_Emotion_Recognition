"""FastAPI application: REST + WebSocket FER service, serves the frontend.

Run locally:  uvicorn app.main:app --app-dir backend --reload --port 8000
Endpoints are documented at /docs (Swagger UI).
"""
from __future__ import annotations

import base64
import io
import logging
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from . import config
from .analytics import SessionStore
from .downloader import ensure_models
from .emotions import AROUSAL, COLORS, EMOJI, EMOTIONS, VALENCE
from .pipeline import PRIVACY_MODES, Pipeline
from .schemas import FrameRequest, SessionCreate

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("fer.main")

@asynccontextmanager
async def lifespan(_app: FastAPI):
    global pipeline
    status = ensure_models() if config.AUTO_DOWNLOAD_MODELS else {"fer_model": False, "yunet_model": False}
    log.info("model download status: %s", status)
    pipeline = Pipeline()
    yield


app = FastAPI(title="Real-Time Facial Emotion Recognition", version="1.0.0", lifespan=lifespan,
              description="Multi-face FER with MediaPipe landmarks, FER+ ONNX, temporal smoothing and session analytics.")
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS,
                   allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def _static_no_cache(request, call_next):
    """Frontend assets are tiny; never serve stale JS/CSS after a deploy."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response

pipeline: Pipeline | None = None
store = SessionStore()


def _require_pipeline() -> Pipeline:
    if pipeline is None:  # e.g. TestClient without startup event in some setups
        raise HTTPException(status_code=503, detail="Pipeline not initialised yet")
    return pipeline


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _decode_image(raw: bytes) -> np.ndarray:
    if len(raw) > max(config.MAX_IMAGE_BYTES, config.MAX_VIDEO_BYTES) and len(raw) > config.MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Payload too large")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=422, detail="Could not decode image (expected JPEG/PNG/WebP)")
    return img


def _decode_b64(s: str) -> np.ndarray:
    if s.startswith("data:"):
        s = s.split(",", 1)[-1]
    try:
        return _decode_image(base64.b64decode(s, validate=False))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=422, detail="Invalid base64 image")


def _record_faces(session_id: str | None, result: dict) -> None:
    if not session_id:
        return
    for face in result["faces"]:
        store.record(session_id, face)


def _validate_privacy(privacy: str) -> str:
    if privacy not in PRIVACY_MODES:
        raise HTTPException(status_code=422, detail=f"privacy_mode must be one of {PRIVACY_MODES}")
    return privacy


# --------------------------------------------------------------------------- #
# meta endpoints
# --------------------------------------------------------------------------- #
@app.get("/api/health", tags=["meta"])
def health():
    p = pipeline
    return {
        "status": "ok" if p else "starting",
        "service": "fer-app",
        "version": app.version,
        "model_backend": p.classifier.backend if p else "starting",
        "fer_model_loaded": bool(p and p.classifier.model_loaded),
        "detector_backend": p.detector.backend if p else "starting",
        "landmarks_available": bool(p and p.detector.landmarks_available),
        "mediapipe_version": p.detector.mediapipe_version if p else None,
        "models_dir": str(config.MODELS_DIR),
        "emotions": EMOTIONS,
    }


@app.get("/api/emotions", tags=["meta"])
def emotions():
    return {"emotions": [
        {"name": e, "emoji": EMOJI[e], "color": COLORS[e], "valence": VALENCE[e], "arousal": AROUSAL[e]}
        for e in EMOTIONS], "privacy_modes": list(PRIVACY_MODES)}


# --------------------------------------------------------------------------- #
# prediction endpoints
# --------------------------------------------------------------------------- #
@app.post("/api/predict/image", tags=["predict"])
async def predict_image(
    file: UploadFile = File(...),
    privacy_mode: str = Query("none"),
    show_landmarks: bool = Query(True),
    session_id: str | None = Query(None),
    smoothing_window: int | None = Query(None, ge=1, le=30),
):
    """Analyse one uploaded image; returns faces + annotated JPEG (base64)."""
    _validate_privacy(privacy_mode)
    raw = await file.read()
    if len(raw) > config.MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 12 MB limit")
    img = _decode_image(raw)
    key = session_id or "oneshot"
    result = _require_pipeline().analyse(
        img, session_key=key, smoothing_window=smoothing_window,
        privacy=privacy_mode, show_landmarks=show_landmarks, annotate=True,
        track_faces=bool(session_id))
    _record_faces(session_id, result)
    result["session_id"] = session_id
    return result


@app.post("/api/predict/frame", tags=["predict"])
def predict_frame(req: FrameRequest):
    """Analyse one webcam frame (base64 JPEG from canvas). No annotated image
    is returned by default path in the browser flow — the client draws boxes
    itself; set via websocket `annotate` flag if needed."""
    img = _decode_b64(req.image_base64)
    key = req.session_id or "oneshot"
    if req.reset_tracking:
        _require_pipeline().reset_session(key)
    result = _require_pipeline().analyse(
        img, session_key=key, smoothing_window=req.smoothing_window,
        privacy=req.privacy_mode, show_landmarks=req.show_landmarks,
        annotate=req.annotate, track_faces=True)
    _record_faces(req.session_id, result)
    result["session_id"] = req.session_id
    return result


@app.post("/api/predict/video", tags=["predict"])
async def predict_video(
    file: UploadFile = File(...),
    privacy_mode: str = Query("none"),
    show_landmarks: bool = Query(False),
    session_id: str | None = Query(None),
):
    """Sample frames across an uploaded video and return a mood timeline."""
    _validate_privacy(privacy_mode)
    raw = await file.read()
    if len(raw) > config.MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="Video exceeds 120 MB limit")
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(raw)
        tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        if not cap.isOpened():
            raise HTTPException(status_code=422, detail="Could not open video file")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        step = max(1, total // config.MAX_VIDEO_SAMPLE_FRAMES) if total else 15
        pipe = _require_pipeline()
        if session_id:
            pipe.reset_session(session_id)
        timeline, first_annotated, idx, used = [], None, 0, 0
        while True:
            ok, frame = cap.read()
            if not ok or used >= config.MAX_VIDEO_SAMPLE_FRAMES:
                break
            if idx % step == 0:
                res = pipe.analyse(frame, session_key=session_id or "video",
                                   privacy=privacy_mode, show_landmarks=show_landmarks,
                                   annotate=(used == 0 and bool(session_id is None)), track_faces=True)
                if used == 0:
                    first_annotated = res["annotated_image_jpeg_b64"]
                for face in res["faces"]:
                    ev = {"timestamp_seconds": round(idx / max(fps, 1), 2),
                          "track_id": face["track_id"], "dominant_emotion": face["dominant_emotion"],
                          "confidence": face["confidence"], "valence": face["valence"],
                          "arousal": face["arousal"], "engagement": face["engagement"],
                          "probabilities": face["probabilities"]}
                    timeline.append(ev)
                    if session_id:
                        store.record(session_id, face, timestamp=time.time())
                used += 1
            idx += 1
        cap.release()
        from collections import Counter
        counts = Counter(e["dominant_emotion"] for e in timeline)
        return {"frames_sampled": used, "total_frames": total, "fps": fps,
                "events": timeline, "dominant_emotion_counts": dict(counts),
                "overall_dominant_emotion": counts.most_common(1)[0][0] if counts else None,
                "annotated_first_frame_jpeg_b64": first_annotated, "session_id": session_id}
    finally:
        Path(tmp.name).unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# websocket live stream
# --------------------------------------------------------------------------- #
@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    """Send JSON: {image_base64, session_id?, privacy_mode?, show_landmarks?, smoothing_window?}
    Receive the same AnalysisResponse JSON per frame."""
    await ws.accept()
    pipe = _require_pipeline()
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "ping":
                await ws.send_json({"type": "pong"})
                continue
            if msg.get("reset"):
                pipe.reset_session(msg.get("session_id") or "ws")
                await ws.send_json({"type": "reset_ok"})
                continue
            img = _decode_b64(msg["image_base64"])
            key = msg.get("session_id") or "ws"
            result = pipe.analyse(
                img, session_key=key,
                smoothing_window=msg.get("smoothing_window"),
                privacy=_validate_privacy(msg.get("privacy_mode", "none")),
                show_landmarks=bool(msg.get("show_landmarks", True)),
                annotate=bool(msg.get("annotate", False)), track_faces=True)
            _record_faces(msg.get("session_id"), result)
            result["session_id"] = msg.get("session_id")
            result["type"] = "analysis"
            await ws.send_json(result)
    except (WebSocketDisconnect, KeyError, HTTPException):
        return


# --------------------------------------------------------------------------- #
# sessions + export
# --------------------------------------------------------------------------- #
@app.post("/api/sessions", tags=["sessions"])
def create_session(body: SessionCreate | None = None):
    return store.create((body.label if body else "") or "")


@app.get("/api/sessions", tags=["sessions"])
def list_sessions():
    return {"sessions": store.list_sessions()}


@app.get("/api/sessions/{session_id}", tags=["sessions"])
def get_session(session_id: str):
    s = store.summary(session_id)
    if not s:
        raise HTTPException(status_code=404, detail="Session not found")
    return {**s, "events": store.timeline(session_id)[-500:]}


@app.get("/api/sessions/{session_id}/export", tags=["sessions"])
def export_session(session_id: str, format: str = Query("json", pattern="^(json|csv)$")):
    if format == "json":
        data = store.export_json(session_id)
        media, name = "application/json", f"fer-session-{session_id}.json"
    else:
        data = store.export_csv(session_id)
        media, name = "text/csv", f"fer-session-{session_id}.csv"
    if data is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return Response(content=data, media_type=media,
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


# Root JSON (when frontend not mounted, e.g. API-only deploys)
@app.get("/", include_in_schema=False)
def root():
    if (config.FRONTEND_DIR / "index.html").exists():
        return Response(content=(config.FRONTEND_DIR / "index.html").read_text(encoding="utf-8"),
                        media_type="text/html")
    return JSONResponse({"service": "fer-app", "docs": "/docs", "health": "/api/health"})


# Static frontend (mounted last so /api routes win)
if config.FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(config.FRONTEND_DIR)), name="static")
