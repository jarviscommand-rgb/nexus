import asyncio
import base64
import io
import json
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from pydantic import BaseModel
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

import database as db
from face_engine import FaceEngine
from expression_engine import ExpressionEngine
from engagement_engine import EngagementEngine
from transcription_engine import TranscriptionEngine

app = FastAPI(title="Attendance App")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── State ────────────────────────────────────────────────────────────────────
face_engine: Optional[FaceEngine] = None
expr_engine: Optional[ExpressionEngine] = None
engagement_engine: Optional[EngagementEngine] = None
transcription_engine: Optional[TranscriptionEngine] = None

camera_frame: Optional[np.ndarray] = None
camera_lock = threading.Lock()
camera_thread: Optional[threading.Thread] = None
camera_running = False

current_session_id: Optional[int] = None
emotion_history: dict = defaultdict(list)  # person_id -> [(timestamp, emotion)]

enrolled_cache: list = []
enrolled_cache_lock = threading.Lock()


def camera_worker():
    global camera_frame, camera_running
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    while camera_running:
        ret, frame = cap.read()
        if ret:
            with camera_lock:
                camera_frame = frame.copy()
        time.sleep(0.05)  # ~20fps capture
    cap.release()


def start_camera():
    global camera_thread, camera_running
    if camera_thread and camera_thread.is_alive():
        return
    camera_running = True
    camera_thread = threading.Thread(target=camera_worker, daemon=True)
    camera_thread.start()


def stop_camera():
    global camera_running
    camera_running = False


async def refresh_enrolled_cache():
    global enrolled_cache
    persons = await db.get_persons_with_embeddings()
    with enrolled_cache_lock:
        enrolled_cache = persons


# ── Startup ───────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    global face_engine, expr_engine, engagement_engine, transcription_engine
    Path("data/photos").mkdir(parents=True, exist_ok=True)
    await db.init_db()
    face_engine = FaceEngine()
    expr_engine = ExpressionEngine()
    engagement_engine = EngagementEngine()
    transcription_engine = TranscriptionEngine()
    await refresh_enrolled_cache()
    start_camera()


@app.on_event("shutdown")
async def shutdown():
    stop_camera()


# ── Enroll ────────────────────────────────────────────────────────────────────
@app.post("/enroll")
async def enroll(name: str = Form(...), photo: UploadFile = File(...)):
    contents = await photo.read()
    embedding = face_engine.extract_embedding(contents)
    if embedding is None:
        raise HTTPException(status_code=400, detail="No face detected in uploaded photo")

    # Save photo
    photo_path = f"data/photos/{name}_{int(time.time())}.jpg"
    with open(photo_path, "wb") as f:
        f.write(contents)

    person_id = await db.add_person(name, photo_path, embedding)
    await refresh_enrolled_cache()
    return {"id": person_id, "name": name, "message": "Enrolled successfully"}


@app.get("/persons")
async def list_persons():
    return await db.get_all_persons()


@app.delete("/persons/{person_id}")
async def remove_person(person_id: int):
    await db.delete_person(person_id)
    await refresh_enrolled_cache()
    return {"message": "Deleted"}


# ── Attendance ────────────────────────────────────────────────────────────────
class SessionStartRequest(BaseModel):
    name: Optional[str] = None

@app.post("/attendance/start")
async def attendance_start(body: SessionStartRequest = SessionStartRequest()):
    global current_session_id
    current_session_id = await db.start_session(body.name)
    engagement_engine.reset()
    return {"session_id": current_session_id, "message": "Session started"}


@app.post("/attendance/stop")
async def attendance_stop():
    global current_session_id
    if current_session_id is None:
        raise HTTPException(status_code=400, detail="No active session")

    # If recording is active, stop and transcribe before clearing session
    if transcription_engine.is_recording:
        transcript = transcription_engine.stop_recording()
        if transcript:
            summary = transcript[:500] + ("..." if len(transcript) > 500 else "")
            await db.save_transcript(current_session_id, transcript, summary)

    await db.stop_session(current_session_id)
    sid = current_session_id
    current_session_id = None
    emotion_history.clear()
    engagement_engine.reset()
    return {"session_id": sid, "message": "Session stopped"}


@app.get("/attendance/current")
async def attendance_current():
    if current_session_id is None:
        return []
    records = await db.get_session_attendance(current_session_id)
    now = datetime.utcnow()
    result = []
    for r in records:
        first = datetime.fromisoformat(r["first_seen"])
        last = datetime.fromisoformat(r["last_seen"])
        duration = int((last - first).total_seconds())
        result.append({
            "name": r["name"],
            "first_seen": r["first_seen"],
            "last_seen": r["last_seen"],
            "duration_seconds": duration,
            "present": (now - last).total_seconds() < 5,
        })
    return result


@app.get("/attendance/sessions")
async def list_sessions():
    return await db.get_all_sessions()


@app.get("/attendance/sessions/{session_id}/export")
async def export_session(session_id: int):
    records = await db.get_session_attendance(session_id)
    engagement = await db.get_session_engagement(session_id)

    # Build avg engagement per person
    eng_by_name: dict[str, list[float]] = defaultdict(list)
    for e in engagement:
        eng_by_name[e["name"]].append(e["composite_score"])
    avg_eng: dict[str, float] = {
        name: round(sum(scores) / len(scores), 1) for name, scores in eng_by_name.items()
    }

    lines = ["Name,First Seen,Last Seen,Duration (s),Avg Engagement"]
    for r in records:
        first = datetime.fromisoformat(r["first_seen"])
        last = datetime.fromisoformat(r["last_seen"])
        duration = int((last - first).total_seconds())
        eng_score = avg_eng.get(r["name"], "")
        lines.append(f"{r['name']},{r['first_seen']},{r['last_seen']},{duration},{eng_score}")
    csv_content = "\n".join(lines)
    return StreamingResponse(
        io.BytesIO(csv_content.encode()),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=session_{session_id}.csv"},
    )


@app.get("/attendance/sessions/{session_id}/transcript")
async def get_transcript(session_id: int):
    return await db.get_session_transcript(session_id)


# ── Recording ─────────────────────────────────────────────────────────────────
@app.post("/recording/start")
async def recording_start():
    transcription_engine.start_recording()
    return {"success": True, "message": "Recording started"}


@app.post("/recording/stop")
async def recording_stop():
    transcript = transcription_engine.stop_recording()
    summary = transcript[:500] + ("..." if len(transcript) > 500 else "") if transcript else ""
    if current_session_id and transcript:
        await db.save_transcript(current_session_id, transcript, summary)
    return {"transcript": transcript, "summary": summary}


@app.get("/recording/status")
async def recording_status():
    return {"recording": transcription_engine.is_recording}


# ── Engagement ────────────────────────────────────────────────────────────────
@app.get("/attendance/sessions/{session_id}/engagement")
async def get_engagement(session_id: int):
    return await db.get_session_engagement(session_id)


@app.get("/engagement/live")
async def live_engagement():
    scores = {}
    with enrolled_cache_lock:
        enrolled = list(enrolled_cache)
    name_map = {pid: name for pid, name, _ in enrolled}

    for pid, s in engagement_engine._scores.items():
        scores[pid] = {
            "name": name_map.get(pid, f"Person {pid}"),
            "composite": s["composite"],
            "breakdown": {
                "emotion": s["emotion_score"],
                "attention": s["attention_score"],
                "presence": s["presence_score"],
                "responsiveness": s["responsiveness_score"],
            },
        }
    return {
        "scores": scores,
        "class_average": engagement_engine.get_class_average(),
    }


# ── WebSocket Camera Feed ─────────────────────────────────────────────────────
@app.websocket("/ws/camera")
async def websocket_camera(websocket: WebSocket):
    await websocket.accept()
    frame_count = 0
    try:
        while True:
            await asyncio.sleep(0.1)  # 10fps to client
            with camera_lock:
                frame = camera_frame.copy() if camera_frame is not None else None

            if frame is None:
                await websocket.send_text(json.dumps({"frame": None, "faces": [], "class_average": 0}))
                continue

            frame_count += 1
            annotated = frame.copy()
            face_data = []

            with enrolled_cache_lock:
                enrolled = list(enrolled_cache)

            detected = face_engine.detect_faces(frame)

            for det in detected:
                bbox = det["bbox"]
                emb = det["embedding"]
                head_pose = det.get("pose")
                person_id, name, confidence = face_engine.match_embedding(emb, enrolled)

                # Emotion every 5 frames
                emotion = "neutral"
                if frame_count % 5 == 0:
                    emotion = expr_engine.analyze(frame, bbox)

                # Alert tracking
                alert = False
                engagement_score = 0.0
                score_breakdown = None
                if person_id is not None:
                    now_ts = time.time()
                    emotion_history[person_id].append((now_ts, emotion))
                    # Keep only last 30s
                    emotion_history[person_id] = [
                        (t, e) for t, e in emotion_history[person_id] if now_ts - t < 30
                    ]
                    # Check if confused/sad for >10s
                    concern_emotions = {"confused", "sad"}
                    concern_events = [
                        (t, e) for t, e in emotion_history[person_id]
                        if e in concern_emotions
                    ]
                    if concern_events and (now_ts - concern_events[0][0]) > 10:
                        alert = True

                    # Update engagement
                    engagement_score = engagement_engine.update(
                        person_id, emotion, head_pose, now_ts
                    )
                    score_breakdown = engagement_engine.get_breakdown(person_id)

                    # Update attendance
                    if current_session_id:
                        asyncio.create_task(db.upsert_attendance(current_session_id, person_id))

                    # Save engagement snapshots every 30 seconds (~300 frames at 10fps)
                    if current_session_id and frame_count % 300 == 0 and score_breakdown:
                        asyncio.create_task(
                            db.save_engagement_snapshot(
                                current_session_id, person_id, score_breakdown
                            )
                        )

                # Draw bounding box
                x1, y1, x2, y2 = bbox
                color = (0, 255, 0) if person_id else (0, 255, 255)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

                fd = {
                    "name": name,
                    "confidence": confidence,
                    "emotion": emotion,
                    "bbox": bbox,
                    "alert": alert,
                    "recognized": person_id is not None,
                    "engagement_score": engagement_score,
                    "score_breakdown": score_breakdown,
                }
                face_data.append(fd)

            # Encode frame
            _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
            frame_b64 = base64.b64encode(buffer).decode()

            class_avg = engagement_engine.get_class_average()
            await websocket.send_text(json.dumps({
                "frame": frame_b64,
                "faces": face_data,
                "class_average": class_avg,
            }))

    except WebSocketDisconnect:
        pass


# ── Static Files ──────────────────────────────────────────────────────────────
app.mount("/data", StaticFiles(directory="data"), name="data")
app.mount("/", StaticFiles(directory="static", html=True), name="static")
