# 🎭 Real-Time Facial Emotion Recognition (FER)

A production-grade, full-stack web application that detects **multiple faces in real time**, tracks them across frames, overlays the **468-point MediaPipe Face Mesh**, classifies **7 emotions** with a pretrained FER+ ONNX model, temporally smooths predictions, and exports **session analytics (CSV/JSON)** — with a privacy mode that anonymises pixels while keeping landmarks + metrics visible.

Built as an engineering mini-project showcase: FastAPI backend, OpenCV + MediaPipe + ONNX Runtime inference on CPU, and a dependency-free HTML/CSS/JS dashboard (no build step, works offline except model download).

```
Live webcam ──WebSocket──┐
Image upload ──REST──────┼─► [YuNet detect] ► [IoU track] ► [FER+ ONNX] ► [temporal smoothing]
Video upload ──REST──────┘        │                                  │
                             [MediaPipe FaceMesh 468 landmarks + head pose (solvePnP)]
                                              │
                              emotion probabilities · valence/arousal/engagement
                                              │
                        live dashboard charts · session timeline · CSV/JSON export
```

## Features

| Area | Implementation |
|---|---|
| **Multi-face real-time** | YuNet ONNX face detection (OpenCV fallback: Haar cascade), greedy IoU tracker assigns stable `track_id`s |
| **Live webcam** | `getUserMedia` → frames (~6 fps, 640 px JPEG) over **WebSocket `/ws/live`** with HTTP `/api/predict/frame` fallback; browser draws boxes/landmarks on a canvas overlay |
| **Uploads** | Image (annotated JPEG returned) and video (up to 90 sampled frames → mood timeline) via drag-and-drop or file picker |
| **7 emotions** | Happy, Sad, Angry, Surprise, Fear, Disgust, Neutral — from the FER+ 8-class model (contempt mass split disgust/neutral, documented in `backend/app/emotions.py`) |
| **Face mesh + pose** | MediaPipe FaceMesh (468 landmarks, refine mode) matched per face; yaw/pitch/roll via `cv2.solvePnP` on canonical anchors. Gracefully disabled if the MediaPipe wheel is unavailable for your interpreter (reported in `/api/health`) |
| **Temporal smoothing** | Per-track sliding-window moving average (default 7, UI slider 1–15) — no frame-to-frame flicker |
| **Dashboard** | Live probability bars, valence/arousal/engagement gauges, per-face cards (pose included), session timeline graph (canvas) |
| **Privacy mode** | `face_blur` (pixelate faces) / `background_blur` (Gaussian-blurred background, sharp faces) — rendered server-side; mesh + metrics remain |
| **Analytics export** | Per-session events (timestamp, dominant emotion, confidence, V/A/E, full probability vector) downloadable as **CSV or JSON** |
| **Deployment** | `Dockerfile`, `docker-compose.yml`, `render.yaml`, `railway.toml`, `/api/health` healthcheck |

## Model pipeline

1. **Detection** — `face_detection_yunet_2023mar.onnx` (OpenCV Zoo) → boxes + scores; Haar fallback if weights missing.
2. **Landmarks** — MediaPipe `FaceMesh(static_image_mode=True, max_num_faces=10, refine_landmarks=True)`, landmarks matched to boxes by centroid distance.
3. **Classification** — `emotion-ferplus-8.onnx` (ONNX Model Zoo, Barsoum et al. 2016, FER2013/FER+ trained CNN): 64×64 grayscale crop → softmax over 8 classes (neutral, happiness, surprise, sadness, anger, disgust, fear, contempt) → mapped to the 7-class taxonomy.
4. **Smoothing & metrics** — sliding-window mean per track; valence/arousal from Russell circumplex weights; `engagement = 0.7·arousal + 0.3·(1 − P(neutral))`.

Weights are **auto-downloaded on first run** into `models/` (≈34 MB FER+ + ≈0.3 MB YuNet). If download/ONNX Runtime is unavailable, a clearly-labelled `heuristic-fallback` classifier keeps the app alive (see `model_backend` in every response and `/api/health`) — results are never silently passed off as model output.

## Project structure

```
fer-app/
├── backend/
│   ├── app/
│   │   ├── main.py        # FastAPI app: REST + WebSocket + static frontend
│   │   ├── pipeline.py    # detect→track→classify→smooth→annotate
│   │   ├── detector.py    # YuNet/Haar + MediaPipe FaceMesh + solvePnP pose
│   │   ├── classifier.py  # FER+ ONNX Runtime (+ labelled fallback)
│   │   ├── tracking.py    # IoU multi-face tracker
│   │   ├── emotions.py    # 7-class taxonomy, V/A weights, TemporalSmoother
│   │   ├── analytics.py   # in-memory sessions + CSV/JSON export
│   │   ├── downloader.py  # first-run model download (mirror-aware)
│   │   ├── schemas.py     # pydantic API models
│   │   └── config.py      # env-overridable settings
│   ├── requirements.txt
│   └── run.py             # `python backend/run.py`
├── frontend/              # index.html + css/styles.css + js/app.js (no build step)
├── models/                # downloaded weights (git-ignored)
├── utils/                 # download_models.py · make_test_image.py
├── tests/                 # pytest unit + API tests
├── Dockerfile · docker-compose.yml · render.yaml · railway.toml
└── .env.example
```

## Quick start (local)

Requires Python **3.11–3.12 recommended** (MediaPipe wheels); 3.13 also runs (MediaPipe optional there).

```bash
cd fer-app
python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt

python utils/download_models.py        # FER+ + YuNet → models/  (or let the server auto-download)
python backend/run.py                  # http://127.0.0.1:8000  (API docs: /docs)
```

Open the URL, grant camera access for live mode, or use **Image/Video upload** / “Use sample face photo”.

### Useful commands

```bash
python utils/make_test_image.py sample_face.jpg
curl -F file=@sample_face.jpg "http://127.0.0.1:8000/api/predict/image?privacy_mode=face_blur&show_landmarks=true"
curl http://127.0.0.1:8000/api/health
pip install -r tests/requirements-test.txt && python -m pytest tests -q
```

## API reference

| Endpoint | Description |
|---|---|
| `GET /api/health` | status, model/detector backends, MediaPipe availability |
| `GET /api/emotions` | 7 emotions with emoji, colour, valence/arousal weights |
| `POST /api/predict/image` | multipart image → faces + annotated JPEG (base64). Params: `privacy_mode`, `show_landmarks`, `session_id`, `smoothing_window` |
| `POST /api/predict/frame` | JSON `{image_base64, session_id?, privacy_mode?, show_landmarks?, smoothing_window?, annotate?}` → per-frame analysis |
| `POST /api/predict/video` | multipart video → sampled-frame timeline + dominant-emotion counts |
| `WS /ws/live` | stream JSON frames, receive analysis JSON per frame (`{"type":"ping"}`, `{"reset":true}` supported) |
| `POST /api/sessions` | create analytics session → `{session_id, …}` |
| `GET /api/sessions` / `GET /api/sessions/{id}` | list / summary + recent events |
| `GET /api/sessions/{id}/export?format=csv\|json` | download session report |

Full interactive docs: **`GET /docs`** (Swagger UI).

## Deployment

### Docker (any cloud)
```bash
cd fer-app
docker compose up --build        # http://127.0.0.1:8000
# or: docker build -t fer-app . && docker run -p 8000:8000 fer-app
```

### Render
1. Push this repo to GitHub. 2. Render → New → Blueprint (uses `render.yaml`) — or Web Service with Docker pointing at `fer-app/Dockerfile`. 3. Deploy; healthcheck hits `/api/health`. HTTPS is provided by Render (required for webcam access).

### Railway
1. New Project → deploy from repo, root directory `fer-app/` (uses `railway.toml` + `Dockerfile`). Railway injects `$PORT`, honoured by the container command.

### Hugging Face Spaces
Create a Docker Space, copy `fer-app/` contents as the Space root (same `Dockerfile`); the app listens on `$PORT` (7860 on Spaces is mapped automatically via `${PORT:-8000}`).

> **First-deploy note:** weights download at container start (needs outbound internet + ~35 MB disk). Mount/persist `models/` (see `docker-compose.yml` volume) to avoid re-downloading on restart. Set `AUTO_DOWNLOAD_MODELS=0` to disable.

## Configuration (env)
`PORT`, `HOST`, `AUTO_DOWNLOAD_MODELS`, `FER_MODEL_PATH`, `YUNET_MODEL_PATH`, `FER_MODELS_DIR`, `SMOOTHING_WINDOW` (default 7), `FACE_SCORE_THRESHOLD` (0.6), `MAX_IMAGE_BYTES`, `MAX_VIDEO_BYTES`, `CORS_ORIGINS` — see `.env.example`.

## Privacy & limitations
- Webcam frames are processed in memory; sessions live in RAM only (no DB, no disk logging of images) — restart clears them.
- FER is **not** mind-reading: the model predicts outward expression categories trained on FER2013; accuracy degrades with occlusion, extreme pose, or low light. Treat outputs as assistive signals, not ground truth, and never use for high-stakes decisions about people.
- Face detection/emotion work best front-facing at ≥80 px face width.

## Credits
FER+ model: Barsoum, Foroosh & Bensaid, *Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution* (arXiv:1608.01041), via ONNX Model Zoo. YuNet: OpenCV Zoo. FaceMesh/468 landmarks & head-pose anchors: MediaPipe. InsightFace-era conventions aside, all inference here is CPU-only ONNX/OpenCV.
