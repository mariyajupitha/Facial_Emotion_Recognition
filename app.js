/* Real-Time FER frontend — vanilla JS, no build step, no CDN (works offline).
   Live mode: getUserMedia frames -> WebSocket /ws/live (HTTP fallback).
   Uploads:   POST /api/predict/image | /api/predict/video */
"use strict";
const $ = (s) => document.querySelector(s);
const EMOTIONS = ["happy", "sad", "angry", "surprise", "fear", "disgust", "neutral"];
const COLORS = { happy: "#22c55e", sad: "#3b82f6", angry: "#ef4444", surprise: "#f59e0b", fear: "#a855f7", disgust: "#84cc16", neutral: "#94a3b8" };
// Bundled locally (the upstream S3 copy sends no CORS headers, so a cross-origin
// fetch would be blocked); also makes the demo button work fully offline.
const SAMPLE_FACE_URL = "/static/assets/sample-face.jpg";

const state = {
  sessionId: null, stream: null, ws: null, wsReady: false,
  inflight: false, fpsCount: 0, fpsWindowStart: performance.now(),
  eventCount: 0, timeline: [], t0: performance.now(),
  lastResult: null,
};

/* ---------- probability bars ---------- */
const probBarsEl = $("#probBars");
for (const e of EMOTIONS) {
  const row = document.createElement("div");
  row.className = "prob-row";
  row.innerHTML = `<span>${e}</span><div class="prob-bar"><i id="bar-${e}" style="background:${COLORS[e]}"></i></div><b id="val-${e}">0%</b>`;
  probBarsEl.appendChild(row);
}

/* ---------- health + session ---------- */
async function loadHealth() {
  try {
    const h = await (await fetch("/api/health")).json();
    setPill("#pillBackend", h.status === "ok", `backend ${h.status}`);
    setPill("#pillModel", h.fer_model_loaded, h.fer_model_loaded ? `FER+ ONNX · ${h.detector_backend}` : `fallback classifier`);
    setPill("#pillMesh", h.landmarks_available, h.landmarks_available ? `FaceMesh ${h.mediapipe_version || ""}` : "FaceMesh unavailable");
  } catch (err) {
    setPill("#pillBackend", false, "backend unreachable");
    setPill("#pillModel", false, "offline");
  }
}
function setPill(sel, ok, text) {
  const el = $(sel); el.textContent = text;
  el.classList.toggle("ok", !!ok); el.classList.toggle("bad", !ok);
}

async function newSession() {
  try {
    const s = await (await fetch("/api/sessions", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" })).json();
    state.sessionId = s.session_id;
  } catch { state.sessionId = "local-" + Math.random().toString(16).slice(2, 10); }
  state.eventCount = 0; state.timeline = []; state.t0 = performance.now();
  $("#sessionId").textContent = "session " + state.sessionId;
  $("#eventCount").textContent = "0 events";
  const exp = `/api/sessions/${state.sessionId}/export`;
  $("#exportCsv").href = exp + "?format=csv";
  $("#exportJson").href = exp + "?format=json";
  drawTimeline();
}

/* ---------- rendering results ---------- */
function gauge(barId, valId, value, min, max) {
  const pct = Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100));
  $(barId).style.width = pct + "%";
  $(valId).textContent = value.toFixed(2);
}

function applyResult(res, { recordTimeline = true } = {}) {
  state.lastResult = res;
  const faces = res.faces || [];
  if (state.sessionId && res.session_id === undefined) res.session_id = state.sessionId;

  const primary = faces[0] || null;
  if (primary) {
    $("#dominantEmotion").textContent = primary.emotion_label || primary.dominant_emotion;
    $("#dominantMeta").textContent =
      `${(primary.confidence * 100).toFixed(0)}% confidence · face #${primary.track_id} · ` +
      `${primary.landmarks_count ? primary.landmarks_count + " landmarks" : "no mesh"}` +
      (primary.head_pose ? ` · yaw ${primary.head_pose.yaw}° pitch ${primary.head_pose.pitch}°` : "");
    for (const e of EMOTIONS) {
      const p = primary.probabilities[e] || 0;
      document.getElementById("bar-" + e).style.width = (p * 100).toFixed(1) + "%";
      document.getElementById("val-" + e).textContent = (p * 100).toFixed(0) + "%";
    }
    gauge("#mValence", "#vValence", primary.valence, -1, 1);
    gauge("#mArousal", "#vArousal", primary.arousal, 0, 1);
    gauge("#mEngagement", "#vEngagement", primary.engagement, 0, 1);
    if (recordTimeline) {
      state.timeline.push({ t: (performance.now() - state.t0) / 1000, valence: primary.valence, arousal: primary.arousal, emotion: primary.dominant_emotion });
      if (state.timeline.length > 900) state.timeline.shift();
      drawTimeline();
    }
  } else {
    $("#dominantEmotion").textContent = "—";
    $("#dominantMeta").textContent = "no face detected in frame";
  }

  const list = $("#faceList");
  list.innerHTML = faces.length ? faces.map(f => `
    <div class="face-card"><b>#${f.track_id} ${f.dominant_emotion}</b> ${(f.confidence * 100).toFixed(0)}%
    · det ${(f.detection_score * 100).toFixed(0)}% · valence ${f.valence.toFixed(2)} · arousal ${f.arousal.toFixed(2)} · engagement ${f.engagement.toFixed(2)}
    ${f.head_pose ? `<br><span class="muted">head pose yaw ${f.head_pose.yaw}° pitch ${f.head_pose.pitch}° roll ${f.head_pose.roll}°</span>` : ""}</div>`).join("")
    : "No faces yet.";

  if (recordTimeline && faces.length) {
    state.eventCount += faces.length;
    $("#eventCount").textContent = `${state.eventCount} events`;
  }
  drawOverlay(res);
}

/* ---------- timeline chart (canvas, no deps) ---------- */
function drawTimeline() {
  const c = $("#timeline"), ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  const cs = getComputedStyle(document.documentElement);
  const bgCol = (cs.getPropertyValue("--card2") || "").trim() || "#0f1729";
  const gridCol = (cs.getPropertyValue("--line") || "").trim() || "#233152";
  const textCol = (cs.getPropertyValue("--muted") || "").trim() || "#8fa3bf";
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = bgCol; ctx.fillRect(0, 0, W, H);
  const padL = 44, padR = 14, padT = 14, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const yFor = (v) => padT + ((1 - v) / 2) * plotH; // v in [-1,1]
  ctx.strokeStyle = gridCol; ctx.fillStyle = textCol; ctx.font = "12px Segoe UI";
  for (const v of [1, 0.5, 0, -0.5, -1]) {
    ctx.beginPath(); ctx.moveTo(padL, yFor(v)); ctx.lineTo(padL + plotW, yFor(v)); ctx.stroke();
    ctx.fillText(v.toFixed(1), 8, yFor(v) + 4);
  }
  $("#timelineEmpty").style.display = state.timeline.length ? "none" : "block";
  if (!state.timeline.length) return;
  const tMax = Math.max(state.timeline[state.timeline.length - 1].t, 5);
  const xFor = (t) => padL + (t / tMax) * plotW;
  // valence band
  ctx.strokeStyle = "#2dd4bf"; ctx.lineWidth = 2; ctx.beginPath();
  state.timeline.forEach((p, i) => i ? ctx.lineTo(xFor(p.t), yFor(p.valence)) : ctx.moveTo(xFor(p.t), yFor(p.valence)));
  ctx.stroke();
  // arousal mapped to same scale (0..1 -> -1..1 space visually at top half)
  ctx.strokeStyle = "#f59e0b"; ctx.beginPath();
  state.timeline.forEach((p, i) => i ? ctx.lineTo(xFor(p.t), yFor(p.arousal * 2 - 1)) : ctx.moveTo(xFor(p.t), yFor(p.arousal * 2 - 1)));
  ctx.stroke();
  ctx.lineWidth = 1;
  ctx.fillStyle = textCol;
  ctx.fillText(`0s`, padL, H - 8);
  ctx.fillText(`${tMax.toFixed(0)}s`, padL + plotW - 28, H - 8);
  ctx.fillStyle = "#2dd4bf"; ctx.fillText("— valence", padL + 10, padT + 4);
  ctx.fillStyle = "#f59e0b"; ctx.fillText("— arousal", padL + 110, padT + 4);
}

/* ---------- overlay drawing (live mode) ---------- */
function drawOverlay(res) {
  const stage = $("#stage"), canvas = $("#overlay"), empty = $("#webcamEmpty");
  const rect = stage.getBoundingClientRect();
  canvas.width = Math.max(320, rect.width); canvas.height = Math.max(240, rect.height);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const annotated = $("#annotatedLive");
  if (res.annotated_image_jpeg_b64) {
    annotated.src = "data:image/jpeg;base64," + res.annotated_image_jpeg_b64;
    annotated.hidden = false; canvas.style.display = "none";
    if (empty) empty.style.display = "none";
    return;
  }
  annotated.hidden = true; annotated.removeAttribute("src"); canvas.style.display = "";
  if (!state.stream) return;
  if (empty) empty.style.display = "none";
  const W = (res.image_size || {}).width || canvas.width, H = (res.image_size || {}).height || canvas.height;
  const sx = canvas.width / W, sy = canvas.height / H;
  for (const f of res.faces || []) {
    const { x, y, width, height } = f.bbox;
    const X = x * sx, Y = y * sy, BW = width * sx, BH = height * sy;
    ctx.strokeStyle = COLORS[f.dominant_emotion] || "#22c55e"; ctx.lineWidth = 2;
    ctx.strokeRect(X, Y, BW, BH);
    const label = `#${f.track_id} ${f.dominant_emotion} ${(f.confidence * 100).toFixed(0)}%`;
    ctx.fillStyle = COLORS[f.dominant_emotion] || "#22c55e";
    ctx.fillRect(X, Math.max(0, Y - 22), ctx.measureText(label).width + 92, 22);
    ctx.fillStyle = "#0b1220"; ctx.font = "13px Segoe UI";
    ctx.fillText(label, X + 6, Math.max(15, Y - 6));
    if ($("#showLandmarks").checked && f.landmarks && f.landmarks.length) {
      ctx.fillStyle = "rgba(250,204,21,.85)";
      for (const [lx, ly] of f.landmarks) ctx.fillRect(lx * sx - 1, ly * sy - 1, 2, 2);
    }
  }
}

/* ---------- live webcam over WebSocket ---------- */
function connectWs() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
  ws.onopen = () => { state.wsReady = true; };
  ws.onclose = () => { state.wsReady = false; };
  ws.onerror = () => { state.wsReady = false; };
  ws.onmessage = (ev) => {
    try { const res = JSON.parse(ev.data); if (res.type === "analysis") applyResult(res); }
    catch { /* ignore non-JSON */ }
    state.inflight = false;
  };
  state.ws = ws;
}

const captureCanvas = document.createElement("canvas");
async function sendFrame() {
  const video = $("#webcam");
  if (!state.stream || video.videoWidth === 0 || state.inflight) return;
  const scale = Math.min(1, 640 / video.videoWidth);
  captureCanvas.width = Math.round(video.videoWidth * scale);
  captureCanvas.height = Math.round(video.videoHeight * scale);
  captureCanvas.getContext("2d").drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
  const payload = {
    image_base64: captureCanvas.toDataURL("image/jpeg", 0.72),
    session_id: state.sessionId,
    privacy_mode: $("#privacyMode").value,
    show_landmarks: $("#showLandmarks").checked,
    smoothing_window: parseInt($("#smoothing").value, 10),
    annotate: $("#privacyMode").value !== "none",
  };
  state.inflight = true;
  const tSend = performance.now();
  try {
    if (state.wsReady && state.ws.readyState === 1) {
      state.ws.send(JSON.stringify(payload));
      setTimeout(() => { state.inflight = false; }, 4000); // safety if reply lost
    } else {
      const res = await (await fetch("/api/predict/frame", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
      })).json();
      applyResult(res); state.inflight = false;
    }
    state.fpsCount++;
    if (tSend - state.fpsWindowStart >= 1000) {
      $("#fpsLabel").textContent = `~${state.fpsCount} fps analysis`;
      state.fpsCount = 0; state.fpsWindowStart = tSend;
    }
  } catch (err) {
    state.inflight = false;
    $("#fpsLabel").textContent = "stream error: " + err.message;
  }
}

let liveTimer = null;
async function toggleCamera() {
  const btn = $("#btnCam");
  if (state.stream) {
    state.stream.getTracks().forEach(t => t.stop());
    state.stream = null; clearInterval(liveTimer); liveTimer = null;
    $("#webcam").removeAttribute("srcObject");
    $("#webcamEmpty").style.display = "flex";
    $("#annotatedLive").hidden = true;
    btn.textContent = "▶ Start webcam"; btn.classList.add("primary");
    return;
  }
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 } }, audio: false });
    $("#webcam").srcObject = state.stream;
    if (!state.ws || state.ws.readyState > 1) connectWs();
    btn.textContent = "⏹ Stop webcam"; btn.classList.remove("primary");
    liveTimer = setInterval(sendFrame, 160); // ~6 fps server analysis (skips while inflight)
    sendFrame();
  } catch (err) {
    $("#fpsLabel").textContent = "Camera unavailable: " + err.message + " (use image upload instead)";
  }
}

/* ---------- uploads ---------- */
function currentOpts() {
  return {
    privacy: $("#privacyMode").value,
    landmarks: $("#showLandmarks").checked,
    smoothing: parseInt($("#smoothing").value, 10),
  };
}
async function analyseImageFile(fileOrBlob, name = "image.jpg") {
  const o = currentOpts();
  const fd = new FormData();
  fd.append("file", fileOrBlob, name);
  const qs = new URLSearchParams({ privacy_mode: o.privacy, show_landmarks: String(o.landmarks), smoothing_window: String(o.smoothing) });
  if (state.sessionId) qs.set("session_id", state.sessionId);
  const res = await (await fetch(`/api/predict/image?${qs}`, { method: "POST", body: fd })).json();
  if (res.detail) throw new Error(res.detail);
  const img = $("#uploadPreview");
  img.src = res.annotated_image_jpeg_b64 ? "data:image/jpeg;base64," + res.annotated_image_jpeg_b64 : URL.createObjectURL(fileOrBlob);
  $("#uploadEmpty").style.display = "none";
  applyResult(res, { recordTimeline: true });
  return res;
}

async function analyseVideoFile(file) {
  const o = currentOpts();
  $("#videoStatus").textContent = "Processing video on server…";
  const fd = new FormData(); fd.append("file", file);
  const qs = new URLSearchParams({ privacy_mode: o.privacy, show_landmarks: String(o.landmarks) });
  if (state.sessionId) qs.set("session_id", state.sessionId);
  const res = await (await fetch(`/api/predict/video?${qs}`, { method: "POST", body: fd })).json();
  if (res.detail) throw new Error(res.detail);
  $("#videoStatus").textContent =
    `${res.frames_sampled} frames sampled · overall dominant: ${res.overall_dominant_emotion || "—"} ` +
    `(${Object.entries(res.dominant_emotion_counts || {}).map(([k, v]) => `${k}:${v}`).join(", ")})`;
  if (res.annotated_first_frame_jpeg_b64) {
    $("#videoFirstFrame").src = "data:image/jpeg;base64," + res.annotated_first_frame_jpeg_b64;
    $("#videoEmpty").style.display = "none";
  }
  // feed timeline from sampled events
  for (const e of res.events || []) {
    state.timeline.push({ t: e.timestamp_seconds, valence: e.valence, arousal: e.arousal, emotion: e.dominant_emotion });
  }
  state.eventCount += (res.events || []).length;
  $("#eventCount").textContent = `${state.eventCount} events`;
  drawTimeline();
  const first = (res.events || [])[0];
  if (first) {
    const fake = { faces: [{ track_id: first.track_id, bbox: { x: 0, y: 0, width: 1, height: 1 }, detection_score: 1,
      dominant_emotion: first.dominant_emotion, emotion_label: first.dominant_emotion, confidence: first.confidence,
      probabilities: first.probabilities, valence: first.valence, arousal: first.arousal, engagement: first.engagement,
      head_pose: null, landmarks_count: 0, landmarks: [] }], image_size: { width: 1, height: 1 } };
    applyResult(fake, { recordTimeline: false });
  }
}

/* ---------- wiring ---------- */
document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    tab.classList.add("active");
    $("#panel-" + tab.dataset.tab).classList.add("active");
  });
});
$("#btnCam").addEventListener("click", toggleCamera);
$("#btnSnapshot").addEventListener("click", sendFrame);
$("#smoothing").addEventListener("input", (e) => { $("#smoothOut").textContent = e.target.value; });
$("#btnNewSession").addEventListener("click", async () => {
  await newSession();
  if (state.wsReady) state.ws.send(JSON.stringify({ type: "reset", session_id: state.sessionId }));
});
$("#imageInput").addEventListener("change", async (e) => {
  const f = e.target.files[0]; if (!f) return;
  try { await analyseImageFile(f, f.name); } catch (err) { $("#faceList").textContent = "Error: " + err.message; }
});
$("#videoInput").addEventListener("change", async (e) => {
  const f = e.target.files[0]; if (!f) return;
  try { await analyseVideoFile(f); } catch (err) { $("#videoStatus").textContent = "Error: " + err.message; }
});
$("#btnImageSample").addEventListener("click", async () => {
  try {
    const blob = await (await fetch(SAMPLE_FACE_URL)).blob();
    await analyseImageFile(blob, "sample-face.jpg");
  } catch (err) { $("#faceList").textContent = "Could not fetch sample (offline?): " + err.message; }
});
// drag & drop onto image panel
const imageStage = $("#panel-image .stage");
["dragenter", "dragover"].forEach(ev => imageStage.addEventListener(ev, (e) => { e.preventDefault(); imageStage.classList.add("dropzone"); }));
["dragleave", "drop"].forEach(ev => imageStage.addEventListener(ev, (e) => { e.preventDefault(); imageStage.classList.remove("dropzone"); }));
imageStage.addEventListener("drop", async (e) => {
  const f = e.dataTransfer.files[0]; if (!f) return;
  try { await analyseImageFile(f, f.name); } catch (err) { $("#faceList").textContent = "Error: " + err.message; }
});
window.addEventListener("resize", () => { if (state.lastResult) drawOverlay(state.lastResult); });

/* ---------- theme toggle (dark default / light, persisted) ---------- */
function syncThemeToggle() {
  const light = document.documentElement.dataset.theme === "light";
  $("#themeToggle").textContent = light ? "🌙 Dark" : "☀️ Light";
}
$("#themeToggle").addEventListener("click", () => {
  const nowLight = document.documentElement.dataset.theme !== "light";
  document.documentElement.dataset.theme = nowLight ? "light" : "dark";
  try { localStorage.setItem("fer-theme", nowLight ? "light" : "dark"); } catch (e) { /* private mode */ }
  syncThemeToggle();
  drawTimeline();
  if (state.lastResult) drawOverlay(state.lastResult);
});

loadHealth();
newSession();
syncThemeToggle();
drawTimeline();
