"""In-memory session analytics store + CSV/JSON export.

A *session* groups prediction events (one per face per analysed frame).
Live webcam clients create a session, pass its id with every frame, and
download the report afterwards. Nothing is persisted to disk by default,
which keeps the privacy story simple: closing the server drops the data.
"""
from __future__ import annotations

import csv
import io
import json
import time
import uuid
from collections import Counter
from typing import Dict, List, Optional

from .emotions import EMOTIONS


class SessionStore:
    def __init__(self):
        self._sessions: Dict[str, dict] = {}

    def create(self, label: str = "") -> dict:
        sid = uuid.uuid4().hex[:12]
        s = {"session_id": sid, "label": label or f"session-{sid}",
             "created_at": time.time(), "events": []}
        self._sessions[sid] = s
        return self._summary(s)

    def get_or_create(self, session_id: Optional[str]) -> dict:
        if session_id and session_id in self._sessions:
            return self._sessions[session_id]
        sid = session_id or uuid.uuid4().hex[:12]
        s = {"session_id": sid, "label": f"session-{sid}", "created_at": time.time(), "events": []}
        self._sessions[sid] = s
        return s

    def record(self, session_id: str, face: dict, timestamp: float | None = None) -> None:
        s = self.get_or_create(session_id)
        ev = {
            "timestamp": timestamp if timestamp is not None else time.time(),
            "track_id": face.get("track_id"),
            "dominant_emotion": face.get("dominant_emotion"),
            "confidence": face.get("confidence"),
            "valence": face.get("valence"), "arousal": face.get("arousal"),
            "engagement": face.get("engagement"),
            "probabilities": face.get("probabilities", {}),
        }
        s["events"].append(ev)
        if len(s["events"]) > 50_000:  # safety cap for long sessions
            s["events"] = s["events"][-50_000:]

    def list_sessions(self) -> List[dict]:
        return [self._summary(s) for s in self._sessions.values()]

    def summary(self, session_id: str) -> Optional[dict]:
        s = self._sessions.get(session_id)
        return self._summary(s) if s else None

    def timeline(self, session_id: str) -> List[dict]:
        s = self._sessions.get(session_id)
        return list(s["events"]) if s else []

    def _summary(self, s: dict) -> dict:
        events = s["events"]
        dom = Counter(e["dominant_emotion"] for e in events if e.get("dominant_emotion"))
        avg_conf = (sum(e["confidence"] or 0 for e in events) / len(events)) if events else 0.0
        avg_eng = (sum(e["engagement"] or 0 for e in events) / len(events)) if events else 0.0
        return {
            "session_id": s["session_id"], "label": s["label"],
            "created_at": s["created_at"], "event_count": len(events),
            "duration_seconds": round((events[-1]["timestamp"] - s["created_at"]), 2) if events else 0.0,
            "dominant_emotion_counts": dict(dom),
            "overall_dominant_emotion": dom.most_common(1)[0][0] if dom else None,
            "mean_confidence": round(avg_conf, 4), "mean_engagement": round(avg_eng, 4),
            "emotions_tracked": EMOTIONS,
        }

    def export_json(self, session_id: str) -> Optional[str]:
        s = self._sessions.get(session_id)
        if not s:
            return None
        payload = {"session": self._summary(s), "events": s["events"]}
        return json.dumps(payload, indent=2)

    def export_csv(self, session_id: str) -> Optional[str]:
        s = self._sessions.get(session_id)
        if not s:
            return None
        buf = io.StringIO()
        fields = ["timestamp_iso", "timestamp", "track_id", "dominant_emotion", "confidence",
                  "valence", "arousal", "engagement"] + EMOTIONS
        w = csv.DictWriter(buf, fieldnames=fields)
        w.writeheader()
        for e in s["events"]:
            row = {k: e.get(k) for k in fields if k in e}
            row["timestamp_iso"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(e["timestamp"]))
            for em in EMOTIONS:
                row[em] = round(float(e.get("probabilities", {}).get(em, 0.0)), 6)
            w.writerow(row)
        return buf.getvalue()
