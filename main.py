import asyncio
import base64
import gc
import io
import json
import os
import sys
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

import cv2
import numpy as np
from pydantic import BaseModel
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

import database as db
from face_engine import FaceEngine, RecognitionTracker, compute_iou
from expression_engine import ExpressionEngine
from engagement_engine import EngagementEngine
from transcription_engine import TranscriptionEngine
from meeting_engine import MeetingEngine
from behavioral_engine import BehavioralEngine
from nlp_engine import NLPEngine
from face_identification import FaceIdentificationPipeline
from intelligence_report import generate_intelligence_report, generate_quick_insight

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
meeting_engine: Optional[MeetingEngine] = None
behavioral_engine: Optional[BehavioralEngine] = None
nlp_engine: Optional[NLPEngine] = None
face_id_pipeline: Optional[FaceIdentificationPipeline] = None

camera_frame: Optional[np.ndarray] = None
camera_lock = threading.Lock()
camera_thread: Optional[threading.Thread] = None
camera_running = False

current_session_id: Optional[int] = None
current_mode: str = "classroom"  # "classroom" or "meeting"
emotion_history: dict = defaultdict(list)
previous_scores: dict = {}
_next_unknown_id: int = -1  # Negative IDs for unknown faces
_unknown_id_map: dict = {}  # track entries: {bbox, unknown_id, last_seen, assigned_at}
recognition_tracker: Optional[RecognitionTracker] = None

enrolled_cache: list = []
enrolled_cache_lock = threading.Lock()

# ── Performance: processing cache ────────────────────────────────────────────
DETECT_EVERY_N = 1       # Run detection every frame (at 3fps this is fine)
RECOGNIZE_EVERY_N = 3    # Run full recognition every 3rd frame (~1/sec at 3fps)
PROCESS_FRAME_W = 320    # Downscale width for detection
JPEG_QUALITY = 65

_executor = ThreadPoolExecutor(max_workers=2)
_processing_lock = threading.Lock()  # Non-blocking: return cache if busy

_cached_detections = []   # Last detection results (bboxes + landmarks)
_cached_identities = {}   # bbox_key -> (person_id, name, confidence) from last recognition
_frame_counter = 0
_perf_log_interval = 10   # Log timing every N frames
_perf_times = deque(maxlen=100)  # Rolling timing buffer (bounded)

# ── Adaptive frame skip ─────────────────────────────────────────────────────
_adaptive_skip = 1
_frame_timing = deque(maxlen=30)

camera_available = False


def camera_worker():
    global camera_frame, camera_running, camera_available
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[WARN] No local camera available — /ws/camera will return empty frames. "
              "Clients should use /ws/process with their own camera.")
        camera_available = False
        return
    camera_available = True
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 20)
    while camera_running:
        ret, frame = cap.read()
        if ret:
            with camera_lock:
                camera_frame = frame
        time.sleep(0.03)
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


# ── Background maintenance tasks ─────────────────────────────────────────────

async def _periodic_gc():
    """Run garbage collection every 60 seconds to prevent memory leaks."""
    while True:
        await asyncio.sleep(60)
        collected = gc.collect()
        if collected > 100:
            print(f"[GC] Collected {collected} objects")


async def _periodic_cache_cleanup():
    """Clean up stale caches every 5 minutes."""
    while True:
        await asyncio.sleep(300)
        now = time.time()
        cleaned = 0

        # Clean unknown face tracks older than 1 hour
        stale_unknown = [
            k for k, entry in _unknown_id_map.items()
            if now - entry["last_seen"] > 3600
        ]
        for k in stale_unknown:
            del _unknown_id_map[k]
            cleaned += 1

        # Clean emotion_history entries older than 30s and cap at 1000 per person
        stale_emotion_pids = []
        for pid in list(emotion_history.keys()):
            # Remove old entries
            emotion_history[pid] = [
                (t, e) for t, e in emotion_history[pid] if now - t < 30
            ]
            # Cap at 1000
            if len(emotion_history[pid]) > 1000:
                emotion_history[pid] = emotion_history[pid][-1000:]
            # Remove persons not seen in 30 minutes
            if emotion_history[pid]:
                last_seen = emotion_history[pid][-1][0]
                if now - last_seen > 1800:
                    stale_emotion_pids.append(pid)
            else:
                stale_emotion_pids.append(pid)

        for pid in stale_emotion_pids:
            del emotion_history[pid]
            cleaned += 1

        # Clean behavioral engine states for people not seen in 30 minutes
        if behavioral_engine is not None:
            stale_behavioral = [
                pid for pid, state in behavioral_engine._person_state.items()
                if now - state.last_update > 1800
            ]
            for pid in stale_behavioral:
                del behavioral_engine._person_state[pid]
                behavioral_engine._person_names.pop(pid, None)
                cleaned += 1

        # Clean engagement engine data for people not seen in 30 minutes
        if engagement_engine is not None:
            stale_engagement = [
                pid for pid, state in engagement_engine._students.items()
                if state.presences and now - state.presences[-1] > 1800
            ]
            for pid in stale_engagement:
                engagement_engine._students.pop(pid, None)
                engagement_engine._scores.pop(pid, None)
                engagement_engine._timeline.pop(pid, None)
                engagement_engine._last_event_time.pop(pid, None)
                cleaned += 1

        if cleaned > 0:
            print(f"[CLEANUP] Removed {cleaned} stale entries "
                  f"(unknown_tracks={len(stale_unknown)}, "
                  f"emotion={len(stale_emotion_pids)})")


# ── Heavy processing in thread pool ──────────────────────────────────────────
def _build_results_from_cache(enrolled):
    """Return results from cached detections when processor is busy."""
    results = []
    for det in _cached_detections:
        bbox = det["bbox"]
        landmarks = det.get("landmarks")
        landmark_count = det.get("landmark_count", 0)
        head_pose = det.get("pose")
        cx = (bbox[0] + bbox[2]) // 2
        cy = (bbox[1] + bbox[3]) // 2
        person_id, name, confidence, recognition_status = _find_closest_identity(cx, cy)
        emotion = expr_engine.analyze_from_landmarks(landmarks, landmark_count)
        mouth_ratio = EngagementEngine.compute_mouth_ratio(landmarks, landmark_count)
        results.append({
            "person_id": person_id,
            "name": name,
            "confidence": confidence,
            "recognition_status": recognition_status,
            "bbox": bbox,
            "emotion": emotion,
            "head_pose": head_pose,
            "landmarks": landmarks,
            "landmark_count": landmark_count,
            "mouth_ratio": mouth_ratio,
        })
    return results


def _process_frame_sync(frame, enrolled, frame_count):
    """Run face detection and matching in a thread.
    
    Two-tier processing for speed:
    - Every frame: detection + landmarks (~15ms)
    - Every RECOGNIZE_EVERY_N frames: full detection with embeddings (~40-80ms)
    
    Emotion is derived from landmarks (FREE) instead of FER CNN.
    """
    t0 = time.time()

    # Non-blocking: if another thread is processing, return cached results
    if not _processing_lock.acquire(blocking=False):
        print(f"[PERF] Frame {frame_count}: BUSY, returning cached ({len(_cached_detections)} faces)")
        return _build_results_from_cache(enrolled)
    
    try:
        return _do_process_frame(frame, enrolled, frame_count, t0)
    finally:
        _processing_lock.release()


def _do_process_frame(frame, enrolled, frame_count, t0):
    """Actual frame processing (called under lock)."""
    global _cached_detections, _cached_identities

    do_detect = (frame_count % DETECT_EVERY_N == 0)
    do_recognize = (frame_count % RECOGNIZE_EVERY_N == 0)

    h, w = frame.shape[:2]
    scale = PROCESS_FRAME_W / w if w > PROCESS_FRAME_W else 1.0
    if scale < 1.0:
        small = cv2.resize(frame, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_LINEAR)
    else:
        small = frame
        scale = 1.0

    t_resize = time.time() - t0

    if do_detect:
        t_det_start = time.time()
        if do_recognize:
            # Full pipeline: detection + landmarks + embeddings
            raw_detections = face_engine.detect_faces(small)
        else:
            # Fast pipeline: detection + landmarks only (no embeddings)
            raw_detections = face_engine.detect_faces_fast(small)
        t_det_end = time.time()
        print(f"[PERF] Frame {frame_count}: {'FULL' if do_recognize else 'FAST'} "
              f"detect={int((t_det_end-t_det_start)*1000)}ms "
              f"resize={int(t_resize*1000)}ms "
              f"faces={len(raw_detections)} "
              f"img={small.shape[1]}x{small.shape[0]}")

        detections = []
        for det in raw_detections:
            bbox = det["bbox"]
            det["bbox"] = [int(b / scale) for b in bbox]
            if det.get("landmarks"):
                det["landmarks"] = [[p[0] / scale, p[1] / scale] + p[2:]
                                    for p in det["landmarks"]]
            detections.append(det)

        # On recognition frames, update RecognitionTracker with voting
        if do_recognize and recognition_tracker is not None:
            now_ts = time.time()
            new_identities = {}
            for det in detections:
                bbox = det["bbox"]
                track_id = recognition_tracker.match_or_create_track(bbox, now_ts)
                det["_track_id"] = track_id
                emb = det.get("embedding")
                if emb is not None:
                    person_id, name, confidence, status = recognition_tracker.update(
                        track_id, emb, enrolled, now_ts
                    )
                    print(f"[RECOG] Frame {frame_count}: matched={name} conf={confidence} "
                          f"status={status} pid={person_id} track={track_id} "
                          f"enrolled_count={len(enrolled)}")
                    cx = (bbox[0] + bbox[2]) // 2
                    cy = (bbox[1] + bbox[3]) // 2
                    new_identities[(cx, cy)] = (person_id, name, confidence, status)
                else:
                    print(f"[RECOG] Frame {frame_count}: embedding is None for a detected face!")
                    # Still get identity from tracker (sticky/pending)
                    person_id, name, confidence, status = recognition_tracker.get_identity(track_id)
                    cx = (bbox[0] + bbox[2]) // 2
                    cy = (bbox[1] + bbox[3]) // 2
                    new_identities[(cx, cy)] = (person_id, name, confidence, status)
            _cached_identities = new_identities
            recognition_tracker.cleanup(now_ts)
            if not new_identities:
                print(f"[RECOG] Frame {frame_count}: WARNING no identities cached "
                      f"(detections={len(detections)}, enrolled={len(enrolled)})")
        elif do_detect and recognition_tracker is not None:
            # Fast frame (no embeddings) — still match bboxes to tracks for identity
            now_ts = time.time()
            new_identities = {}
            for det in detections:
                bbox = det["bbox"]
                track_id = recognition_tracker.match_or_create_track(bbox, now_ts)
                det["_track_id"] = track_id
                person_id, name, confidence, status = recognition_tracker.get_identity(track_id)
                cx = (bbox[0] + bbox[2]) // 2
                cy = (bbox[1] + bbox[3]) // 2
                new_identities[(cx, cy)] = (person_id, name, confidence, status)
            _cached_identities = new_identities

        _cached_detections = detections
    else:
        detections = _cached_detections

    t_detect = time.time() - t0

    # Build results using cached identities + landmark-based emotion
    results = []
    for det in detections:
        bbox = det["bbox"]
        head_pose = det.get("pose")
        landmarks = det.get("landmarks")
        landmark_count = det.get("landmark_count", 0)

        # Match identity from cache using closest bbox center
        cx = (bbox[0] + bbox[2]) // 2
        cy = (bbox[1] + bbox[3]) // 2
        person_id, name, confidence, recognition_status = _find_closest_identity(cx, cy)

        # Emotion from landmarks — FREE, no CNN needed
        emotion = expr_engine.analyze_from_landmarks(landmarks, landmark_count)

        # Compute mouth ratio for meeting mode speaker detection
        mouth_ratio = EngagementEngine.compute_mouth_ratio(landmarks, landmark_count)

        results.append({
            "person_id": person_id,
            "name": name,
            "confidence": confidence,
            "recognition_status": recognition_status,
            "bbox": bbox,
            "emotion": emotion,
            "head_pose": head_pose,
            "landmarks": landmarks,
            "landmark_count": landmark_count,
            "mouth_ratio": mouth_ratio,
        })

    t_total = time.time() - t0

    # Performance logging
    _perf_times.append(t_total)
    if len(_perf_times) >= _perf_log_interval:
        avg = sum(_perf_times) / len(_perf_times) * 1000
        mx = max(_perf_times) * 1000
        mn = min(_perf_times) * 1000
        print(f"[PERF] Last {_perf_log_interval} frames: "
              f"avg={avg:.0f}ms min={mn:.0f}ms max={mx:.0f}ms "
              f"faces={len(results)} "
              f"det={t_detect*1000:.0f}ms "
              f"type={'FULL' if do_recognize else 'FAST' if do_detect else 'CACHE'}")
        _perf_times.clear()

    # Adaptive frame skip: adjust based on rolling average processing time
    global _adaptive_skip
    _frame_timing.append(t_total)
    if len(_frame_timing) >= 5:
        avg_ms = sum(_frame_timing) / len(_frame_timing) * 1000
        if avg_ms > 300:
            _adaptive_skip = 3
        elif avg_ms > 150:
            _adaptive_skip = 2
        elif avg_ms < 100:
            _adaptive_skip = 1

    return results


def _find_closest_identity(cx, cy, max_dist=80):
    """Find the closest cached identity to a bbox center point.

    Returns (person_id, name, confidence, recognition_status).
    """
    if not _cached_identities:
        return None, "Unknown", 0.0, "unknown"

    best_dist = float("inf")
    best_match = (None, "Unknown", 0.0, "unknown")

    for (ix, iy), identity in _cached_identities.items():
        dist = abs(cx - ix) + abs(cy - iy)  # Manhattan distance (fast)
        if dist < best_dist:
            best_dist = dist
            best_match = identity

    if best_dist > max_dist:
        return None, "Unknown", 0.0, "unknown"
    # Handle legacy 3-tuple entries (backward compat during transition)
    if len(best_match) == 3:
        return best_match[0], best_match[1], best_match[2], "unknown"
    return best_match


# ── Startup ───────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    global face_engine, expr_engine, engagement_engine, transcription_engine, meeting_engine, recognition_tracker, behavioral_engine, nlp_engine, face_id_pipeline
    Path("data/photos").mkdir(parents=True, exist_ok=True)
    await db.init_db()
    face_engine = FaceEngine()
    recognition_tracker = RecognitionTracker(
        confirmation_frames=3, sticky_seconds=15.0,
        threshold=0.35, history_size=5,
        iou_threshold=0.3, decay_seconds=10.0,
    )
    expr_engine = ExpressionEngine()
    engagement_engine = EngagementEngine()
    transcription_engine = TranscriptionEngine()
    meeting_engine = MeetingEngine(engagement_engine)
    behavioral_engine = BehavioralEngine()
    nlp_engine = NLPEngine()
    face_id_pipeline = FaceIdentificationPipeline()
    await refresh_enrolled_cache()
    start_camera()
    # Start face identification background worker
    asyncio.create_task(face_id_pipeline.start_worker())
    # Start periodic maintenance tasks
    asyncio.create_task(_periodic_gc())
    asyncio.create_task(_periodic_cache_cleanup())


@app.on_event("shutdown")
async def shutdown():
    stop_camera()


# ── Enroll ────────────────────────────────────────────────────────────────────
@app.post("/enroll")
async def enroll(name: str = Form(...), photo: UploadFile = File(...),
                 live: Optional[str] = Form(None)):
    contents = await photo.read()

    # If live=1 (captured from live camera), use the same pipeline as detection
    # so embeddings are consistent and matching works
    if live == "1":
        embedding = face_engine.extract_embedding_live(contents)
    else:
        embedding = face_engine.extract_embedding(contents)

    if embedding is None:
        raise HTTPException(status_code=400, detail="No face detected in uploaded photo")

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
    global current_session_id, current_mode
    current_session_id = await db.start_session(body.name)
    current_mode = "classroom"
    engagement_engine.reset()
    meeting_engine.reset()
    if behavioral_engine is not None:
        behavioral_engine.reset()
    if nlp_engine is not None:
        nlp_engine.reset()
    if face_id_pipeline is not None:
        face_id_pipeline.reset()
    previous_scores.clear()
    return {"session_id": current_session_id, "message": "Session started"}


@app.post("/attendance/stop")
async def attendance_stop():
    global current_session_id, current_mode

    if current_session_id is None:
        raise HTTPException(status_code=400, detail="No active session")

    # Stop meeting mode if active
    if meeting_engine.active:
        meeting_engine.stop()
        if transcription_engine.is_chunked:
            transcription_engine.stop_chunked()

    if transcription_engine.is_recording and not transcription_engine.is_chunked:
        transcript = transcription_engine.stop_recording()
        if transcript:
            summary = transcript[:500] + ("..." if len(transcript) > 500 else "")
            await db.save_transcript(current_session_id, transcript, summary)

    await db.stop_session(current_session_id)
    sid = current_session_id
    current_session_id = None
    current_mode = "classroom"
    emotion_history.clear()
    engagement_engine.reset()
    meeting_engine.reset()
    if nlp_engine is not None:
        nlp_engine.reset()
    if face_id_pipeline is not None:
        face_id_pipeline.reset()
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


# ── Recording (legacy classroom mode) ────────────────────────────────────────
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


# ── Engagement API ────────────────────────────────────────────────────────────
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
                "gaze": s.get("gaze_score", 0),
                "head_movement": s.get("head_movement_score", 0),
                "blink": s.get("blink_score", 0),
                "proximity": s.get("proximity_score", 0),
                "mouth": s.get("mouth_score", 0),
                "emotion": s.get("emotion_score", 0),
                "presence": s.get("presence_score", 0),
                "temporal": s.get("temporal_score", 0),
            },
        }
    return {
        "scores": scores,
        "class_average": engagement_engine.get_class_average(),
    }


# ── Dashboard API ─────────────────────────────────────────────────────────────
@app.get("/api/dashboard/events")
async def dashboard_events(since: float = 0, limit: int = 100):
    return engagement_engine.get_events(since=since, limit=limit)


@app.get("/api/dashboard/summaries")
async def dashboard_summaries():
    with enrolled_cache_lock:
        enrolled = list(enrolled_cache)
    name_map = {pid: name for pid, name, _ in enrolled}

    summaries = {}
    for pid in engagement_engine._scores:
        name = name_map.get(pid, f"Person {pid}")
        summary = engagement_engine.get_person_summary(pid)
        summary["name"] = name
        summary["person_id"] = pid
        summaries[pid] = summary

    return summaries


@app.get("/api/dashboard/timeline")
async def dashboard_timeline():
    with enrolled_cache_lock:
        enrolled = list(enrolled_cache)
    name_map = {pid: name for pid, name, _ in enrolled}

    timelines = {}
    for pid, data in engagement_engine.get_all_timelines().items():
        timelines[pid] = {
            "name": name_map.get(pid, f"Person {pid}"),
            "data": data,
        }
    return timelines


@app.get("/api/dashboard/alerts")
async def dashboard_alerts():
    return engagement_engine.get_active_alerts()


@app.get("/api/dashboard/heatmap")
async def dashboard_heatmap(bucket_seconds: int = 30):
    """Get engagement heatmap data: time-bucketed scores per person."""
    with enrolled_cache_lock:
        enrolled = list(enrolled_cache)
    name_map = {pid: name for pid, name, _ in enrolled}

    raw = engagement_engine.get_class_heatmap_data(bucket_seconds)
    result = {}
    for pid, data in raw.items():
        data["name"] = name_map.get(pid, f"Person {pid}")
        result[pid] = data
    return result


@app.get("/api/dashboard/trends")
async def dashboard_trends():
    """Get engagement trends for all tracked people."""
    with enrolled_cache_lock:
        enrolled = list(enrolled_cache)
    name_map = {pid: name for pid, name, _ in enrolled}

    trends = {}
    for pid in engagement_engine._scores:
        trends[pid] = {
            "name": name_map.get(pid, f"Person {pid}"),
            "trend": engagement_engine.get_trend(pid),
            "score": engagement_engine.get_score(pid),
        }
    return trends


# ══════════════════════════════════════════════════════════════════════════════
#  MEETING MODE API
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/meeting/start")
async def meeting_start():
    """Start meeting mode. Requires an active session."""
    global current_mode
    if current_session_id is None:
        raise HTTPException(status_code=400, detail="Start a session first")

    if meeting_engine.active:
        return {"message": "Meeting mode already active"}

    current_mode = "meeting"
    await db.update_session_mode(current_session_id, "meeting")
    meeting_engine.start()

    # Start chunked transcription with speaker detection
    def _on_utterance(utterance):
        """Called from transcription thread when a new utterance is ready."""
        # Record reactions from meeting engine
        reactions = meeting_engine.record_reactions_for_utterance(
            utterance.text, utterance.started_at, utterance.ended_at
        )
        # Feed NLP engine and get sentiment for mismatch analysis
        nlp_result = None
        if nlp_engine is not None:
            behavioral_context = {}
            if behavioral_engine is not None:
                for pid, name in behavioral_engine._person_names.items():
                    behavioral_context[name] = behavioral_engine.get_behavioral_state(pid)
            nlp_result = nlp_engine.process_utterance(
                utterance.text, utterance.speaker_name,
                utterance.started_at or time.time(),
                behavioral_context=behavioral_context
            )

        # Store NLP result on utterance for downstream use
        utterance._nlp_result = nlp_result

        # Schedule DB saves on the event loop
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.run_coroutine_threadsafe(
                    _save_utterance_and_reactions(utterance, reactions), loop
                )
        except Exception as e:
            print(f"[Meeting] Error scheduling DB save: {e}")

    def _get_speaker():
        return meeting_engine.get_current_speaker()

    transcription_engine.start_chunked(
        on_utterance=_on_utterance,
        get_speaker=_get_speaker,
    )

    return {"message": "Meeting mode started", "session_id": current_session_id}


async def _save_utterance_and_reactions(utterance, reactions):
    """Persist utterance and its reactions to DB, with behavioral annotations."""
    if current_session_id is None:
        return
    try:
        # Gather behavioral annotations for all non-speaker participants
        behavioral_annotations = None
        if behavioral_engine is not None:
            annotations = {}
            utterance_ts = utterance.started_at or time.time()

            # Determine verbal sentiment from NLP if available
            verbal_sentiment = "neutral"
            nlp_result = getattr(utterance, '_nlp_result', None)
            if nlp_result and nlp_result.get("sentiment"):
                compound = nlp_result["sentiment"].get("compound", 0)
                if compound > 0.3:
                    verbal_sentiment = "positive"
                elif compound < -0.3:
                    verbal_sentiment = "negative"

            for pid, name in behavioral_engine._person_names.items():
                if utterance.speaker_id and pid == utterance.speaker_id:
                    continue  # Skip the speaker
                moment = behavioral_engine.get_moment_context(pid, utterance_ts)
                if moment.get("available"):
                    # Compute verbal-physical mismatch using NLP sentiment
                    mismatch = behavioral_engine.compute_verbal_physical_mismatch(
                        pid, verbal_sentiment
                    )
                    annotations[str(pid)] = {
                        "name": name,
                        "signals": moment.get("active_signals", []),
                        "movement_level": moment.get("movement_level", "unknown"),
                        "scores": moment.get("scores", {}),
                        "mismatch": mismatch,
                    }
            if annotations:
                behavioral_annotations = json.dumps(annotations)

        utterance_id = await db.save_utterance(
            current_session_id,
            utterance.speaker_name,
            utterance.speaker_id or 0,
            utterance.text,
            utterance.started_at,
            utterance.ended_at,
            behavioral_annotations=behavioral_annotations,
        )
        for r in reactions:
            await db.save_reaction(
                utterance_id, r.person_id, r.person_name,
                r.engagement_delta, r.emotion_before, r.emotion_after,
                r.engagement_score,
            )
            # Save key moments
            if abs(r.engagement_delta) >= 10.0:
                delta_dir = "disengaged" if r.engagement_delta < 0 else "became more engaged"
                desc = (f"{r.person_name} {delta_dir} ({r.engagement_delta:+.0f}pts) "
                        f"when {utterance.speaker_name} was speaking. "
                        f"Emotion: {r.emotion_after}.")
                await db.save_key_moment(
                    current_session_id, utterance_id, r.person_id, r.person_name,
                    r.engagement_delta, r.emotion_after, desc,
                    utterance.text[:200] if utterance.text else "",
                )
    except Exception as e:
        print(f"[Meeting] DB save error: {e}")


@app.post("/meeting/stop")
async def meeting_stop():
    """Stop meeting mode. Generates GPT-4o intelligence report."""
    global current_mode
    if not meeting_engine.active:
        return {"message": "Meeting mode not active"}

    # Stop transcription
    utterances = []
    if transcription_engine.is_chunked:
        utterances = transcription_engine.stop_chunked()

    meeting_data = meeting_engine.get_meeting_summary_data()

    # Get behavioral psychology report before stopping
    behavioral_report = None
    if behavioral_engine is not None:
        behavioral_report = behavioral_engine.get_meeting_psychology_report()

    # Compute session duration from meeting_data or fallback
    session_duration = meeting_data.get("session_duration", 0.0)
    if session_duration == 0.0 and meeting_engine._speaker_turns:
        first_turn = meeting_engine._speaker_turns[0]
        session_duration = time.time() - first_turn.started_at

    # Get participant names from meeting_data or fallback
    participant_names = meeting_data.get("participant_names", list(meeting_engine._name_map.values()))

    # Get NLP summary before stopping
    nlp_summary = None
    if nlp_engine is not None:
        nlp_summary = nlp_engine.get_meeting_nlp_summary()

    meeting_engine.stop()
    current_mode = "classroom"

    if current_session_id:
        await db.update_session_mode(current_session_id, "classroom")

    # Generate GPT-4o intelligence report (full behavioral analysis)
    report = await generate_intelligence_report(
        utterances=utterances,
        meeting_data=meeting_data,
        behavioral_report=behavioral_report,
        session_duration=session_duration,
        participant_names=participant_names,
        nlp_summary=nlp_summary,
    )

    # Also generate legacy summary string for backward compat
    summary = report.get("executive_summary", "")
    if isinstance(summary, dict):
        summary = str(summary)

    # Save transcript, summary, and intelligence report
    if current_session_id:
        transcript = transcription_engine.get_full_transcript()
        await db.save_transcript(current_session_id, transcript, summary)
        await db.save_intelligence_report(current_session_id, report)

    return {
        "message": "Meeting mode stopped",
        "summary": summary,
        "intelligence_report": report,
        "utterance_count": len(utterances),
        "behavioral_report": behavioral_report,
    }


async def _generate_meeting_summary(utterances, meeting_data) -> str:
    """Generate a meeting summary using GPT-4o."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key or not utterances:
        return "No transcript available for summary."

    try:
        import openai
        client = openai.OpenAI(api_key=api_key)

        # Build context
        transcript_lines = []
        for u in utterances:
            t = time.strftime("%H:%M:%S", time.localtime(u.started_at))
            transcript_lines.append(f"[{t}] {u.speaker_name}: {u.text}")

        key_moments_text = "\n".join([
            f"- {m['description']} (during: \"{m.get('utterance_text', '')[:100]}\")"
            for m in meeting_data.get("key_moments", [])
        ]) or "No key moments detected."

        prompt = f"""Summarize this meeting. Include:
1. Key topics discussed
2. Notable reactions (who engaged/disengaged and when)
3. Who was most engaged overall
4. Any concerns or confusion observed
5. Action items if mentioned

TRANSCRIPT:
{chr(10).join(transcript_lines)}

KEY MOMENTS (body language cross-referenced with speech):
{key_moments_text}

Write a concise, professional meeting summary."""

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1000,
            temperature=0.3,
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"[Meeting] GPT-4o summary error: {e}")
        return f"Summary generation failed: {str(e)}"


@app.get("/meeting/status")
async def meeting_status():
    """Get current meeting mode status."""
    start_time = None
    if meeting_engine.active and hasattr(meeting_engine, '_start_time'):
        from datetime import datetime as dt
        start_time = dt.fromtimestamp(meeting_engine._start_time).isoformat()
    return {
        "active": meeting_engine.active,
        "mode": current_mode,
        "start_time": start_time,
        "speaker": meeting_engine.get_current_speaker(),
        "recent_utterances": transcription_engine.get_recent_utterances(10),
        "attention_scores": meeting_engine.get_all_attention_scores(),
        "key_moments": meeting_engine.get_key_moments(20),
    }


@app.get("/meeting/transcript")
async def meeting_transcript():
    """Get full meeting transcript with speaker labels and behavioral annotations.

    Returns {lines, utterances, full_text} where lines is formatted
    for the tactical HUD (each with text, timestamp, speaker, sentiment,
    behavioral_annotations).
    """
    utterances = transcription_engine.get_all_utterances()

    # Build lines array for the tactical HUD
    lines = []
    for u in utterances:
        line = {
            "text": u.get("text", ""),
            "timestamp": u.get("timestamp", ""),
            "speaker": u.get("speaker", ""),
            "sentiment": u.get("sentiment", "neutral"),
        }
        # Attach live behavioral context if available
        if behavioral_engine is not None and u.get("timestamp"):
            try:
                ts = float(u["timestamp"]) if u["timestamp"] else time.time()
                behavioral_ctx = {}
                for pid, name in behavioral_engine._person_names.items():
                    if name == u.get("speaker"):
                        continue  # skip speaker
                    moment = behavioral_engine.get_moment_context(pid, ts)
                    if moment.get("available") and moment.get("active_signals"):
                        behavioral_ctx[name] = {
                            "signals": moment["active_signals"],
                            "scores": moment.get("scores", {}),
                        }
                if behavioral_ctx:
                    line["behavioral_annotations"] = behavioral_ctx
            except (ValueError, TypeError):
                pass
        lines.append(line)

    return {
        "lines": lines,
        "utterances": utterances,
        "full_text": transcription_engine.get_full_transcript(),
    }


@app.get("/meeting/reactions")
async def meeting_reactions():
    """Get all reactions."""
    if current_session_id:
        return await db.get_session_reactions(current_session_id)
    return meeting_engine.get_reactions()


@app.get("/meeting/key-moments")
async def meeting_key_moments():
    """Get all key moments."""
    if current_session_id:
        return await db.get_session_key_moments(current_session_id)
    return meeting_engine.get_key_moments()


@app.get("/meeting/summary/{session_id}")
async def meeting_summary(session_id: int):
    """Get stored meeting summary and intelligence report for a session."""
    data = await db.get_session_transcript(session_id)
    return data


# ── Behavioral Psychology API ─────────────────────────────────────────────────

@app.get("/api/behavioral/state")
async def get_all_behavioral_states():
    """Get behavioral state for all tracked people.

    Returns {states: {person_id: {name, agreement, confidence, stress,
    engagement, discomfort, skepticism, flags, last_signal}}} to match
    the tactical HUD's expected format.
    """
    if behavioral_engine is None:
        return {"states": {}}

    states = {}
    for pid, name in getattr(behavioral_engine, '_person_names', {}).items():
        raw = behavioral_engine.get_behavioral_state(pid)
        flags = raw.get("behavioral_flags", [])

        # Get engagement score from engagement engine
        engagement_score = 0.0
        if engagement_engine is not None and pid in engagement_engine._scores:
            engagement_score = engagement_engine._scores[pid].get("composite", 0.0)

        # Determine last notable signal from flags
        last_signal = ""
        if flags:
            last_signal = flags[-1].replace("_", " ").title()

        # Check for genuine smile (duchenne) in flags
        genuine_smile = "duchenne_smile" in flags

        # Compute mirroring score for this person
        mirroring = 0.0
        if behavioral_engine._mirror_scores:
            mirror_vals = [
                v for (a, b), v in behavioral_engine._mirror_scores.items()
                if a == pid or b == pid
            ]
            if mirror_vals:
                mirroring = max(mirror_vals)

        states[str(pid)] = {
            "name": name,
            "agreement": round(raw.get("agreement_score", 50), 1),
            "confidence": round(raw.get("confidence_score", 50), 1),
            "stress": round(raw.get("stress_score", 0), 1),
            "engagement": round(engagement_score, 1),
            "discomfort": round(raw.get("discomfort_score", 0), 1),
            "skepticism": round(raw.get("skepticism_score", 0), 1),
            "deception_risk": round(raw.get("deception_risk_score", 0), 1),
            "flags": flags,
            "last_signal": last_signal,
            "micro_expressions": raw.get("micro_expressions", []),
            "calibrated": raw.get("calibrated", False),
            "genuine_smile": genuine_smile,
            "nodding": "nodding" in flags,
            "mirroring": round(mirroring, 3),
        }

    return {"states": states}


@app.get("/api/behavioral/state/{person_id}")
async def get_person_behavioral_state(person_id: int):
    """Get detailed behavioral state for a specific person."""
    if behavioral_engine is None:
        raise HTTPException(status_code=503, detail="Behavioral engine not initialized")
    return behavioral_engine.get_behavioral_state(person_id)


@app.get("/api/behavioral/history/{person_id}")
async def get_signal_history(person_id: int):
    """Get chronological signal history for a person (feeds person detail view)."""
    if behavioral_engine is None:
        return []
    return behavioral_engine.get_signal_history(person_id)


@app.get("/api/behavioral/dynamics")
async def get_interpersonal_dynamics():
    """Get interpersonal dynamics: gaze matrix, mirroring, dominance, etc."""
    if behavioral_engine is None:
        return {"dynamics": {}}
    return {"dynamics": behavioral_engine.get_interpersonal_dynamics()}


@app.get("/api/behavioral/insights")
async def get_behavioral_insights():
    """Get natural language behavioral insights."""
    if behavioral_engine is None:
        return {"insights": []}
    return {"insights": behavioral_engine.generate_insights()}


@app.get("/api/behavioral/report")
async def get_behavioral_report():
    """Get full meeting psychology report (for GPT-4o processing)."""
    if behavioral_engine is None:
        return {}
    return behavioral_engine.get_meeting_psychology_report()


@app.get("/api/behavioral/moment/{person_id}")
async def get_moment_context(person_id: int, timestamp: float = 0):
    """Get behavioral context at a specific moment for cross-referencing with transcript."""
    if behavioral_engine is None:
        return {}
    ts = timestamp if timestamp > 0 else time.time()
    return behavioral_engine.get_moment_context(person_id, ts)


# ── Shared face processing helper ─────────────────────────────────────────────
async def _process_and_score(frame, frame_count):
    """Process a frame through face detection + engagement scoring.
    Returns list of face_data dicts and class_average float.
    Shared by /ws/camera and /ws/process."""
    global _next_unknown_id
    loop = asyncio.get_event_loop()

    with enrolled_cache_lock:
        enrolled = list(enrolled_cache)

    face_results = await loop.run_in_executor(
        _executor, _process_frame_sync, frame, enrolled, frame_count
    )

    # Periodically clean up stale unknown ID mappings (every 30 frames ~ 10s)
    now_cleanup = time.time()
    if frame_count % 30 == 0 and _unknown_id_map:
        stale_keys = [
            k for k, entry in _unknown_id_map.items()
            if now_cleanup - entry["last_seen"] > 10.0
        ]
        for k in stale_keys:
            del _unknown_id_map[k]

    face_data = []

    for fr in face_results:
        person_id = fr["person_id"]
        name = fr["name"]
        bbox = fr["bbox"]
        emotion = fr["emotion"]
        head_pose = fr["head_pose"]
        landmarks = fr["landmarks"]
        landmark_count = fr["landmark_count"]
        confidence = fr["confidence"]
        recognition_status = fr.get("recognition_status", "unknown")
        mouth_ratio = fr.get("mouth_ratio")

        alert = False
        engagement_score = 0.0
        score_breakdown = None
        unknown_id = None

        # For unknown faces, assign a stable temporary ID using IoU matching
        tracking_id = person_id
        tracking_name = name
        if person_id is None:
            now_ts = time.time()
            # Match to existing unknown by bbox IoU
            best_key = None
            best_iou = 0.0
            for k, entry in list(_unknown_id_map.items()):
                iou = compute_iou(bbox, entry["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_key = k
            if best_iou >= 0.3 and best_key is not None:
                tracking_id = _unknown_id_map[best_key]["unknown_id"]
                # Update bbox and last_seen
                _unknown_id_map[best_key]["bbox"] = bbox
                _unknown_id_map[best_key]["last_seen"] = now_ts
            else:
                # Check if any entry has hysteresis (assigned < 5s ago) with
                # moderate overlap — keep the ID even if detection briefly shifted
                for k, entry in list(_unknown_id_map.items()):
                    if now_ts - entry["assigned_at"] < 5.0:
                        iou = compute_iou(bbox, entry["bbox"])
                        if iou >= 0.15:  # Lower threshold during hysteresis
                            tracking_id = entry["unknown_id"]
                            entry["bbox"] = bbox
                            entry["last_seen"] = now_ts
                            best_key = k
                            break

            if tracking_id is None:
                tracking_id = _next_unknown_id
                _next_unknown_id -= 1
                best_key = tracking_id  # Use the ID as key for new entries
            if best_key is None:
                best_key = tracking_id
            # Store/update the unknown map entry
            _unknown_id_map[best_key] = {
                "bbox": bbox,
                "unknown_id": tracking_id,
                "last_seen": now_ts,
                "assigned_at": _unknown_id_map.get(best_key, {}).get("assigned_at", now_ts),
            }
            unknown_id = tracking_id
            tracking_name = "Unknown"

        # Score ALL faces — recognized and unknown alike
        now_ts = time.time()
        emotion_history[tracking_id].append((now_ts, emotion))
        emotion_history[tracking_id] = [
            (t, e) for t, e in emotion_history[tracking_id] if now_ts - t < 30
        ]
        concern_emotions = {"confused", "sad"}
        concern_events = [
            (t, e) for t, e in emotion_history[tracking_id]
            if e in concern_emotions
        ]
        if concern_events and (now_ts - concern_events[0][0]) > 10:
            alert = True

        engagement_score = engagement_engine.update(
            tracking_id, tracking_name, emotion, head_pose, bbox, landmarks,
            landmark_count, now_ts
        )
        score_breakdown = engagement_engine.get_breakdown(tracking_id)

        # Feed meeting engine if active
        if meeting_engine.active:
            meeting_engine.update(
                person_id=tracking_id,
                name=tracking_name,
                bbox=bbox,
                head_pose=head_pose,
                mouth_ratio=mouth_ratio,
                emotion=emotion,
                engagement_score=engagement_score,
                timestamp=now_ts,
            )

        # Behavioral engine update is batched below (after the per-face loop)

        # Feed face identification pipeline for unknown faces
        if person_id is None and face_id_pipeline is not None:
            # Get embedding from recognition tracker if available
            track_embedding = None
            if recognition_tracker is not None:
                track = recognition_tracker._tracks.get(
                    getattr(fr, '_track_id', None) or
                    (tracking_id if tracking_id and tracking_id < 0 else None)
                )
                if track and hasattr(track, 'embeddings') and track.embeddings:
                    track_embedding = track.embeddings[-1]
                elif fr.get("embedding") is not None:
                    track_embedding = fr["embedding"]
            face_id_pipeline.update_unknown(
                track_id=tracking_id,
                embedding=track_embedding,
                bbox=bbox,
                frame=frame,
                timestamp=now_ts,
            )

        # Only save attendance/snapshots for recognized faces
        if person_id is not None:
            if current_session_id:
                asyncio.create_task(db.upsert_attendance(current_session_id, person_id))

            if current_session_id and frame_count % 300 == 0 and score_breakdown:
                asyncio.create_task(
                    db.save_engagement_snapshot(
                        current_session_id, person_id, score_breakdown
                    )
                )

        # Compute score delta for all faces
        score_delta = 0.0
        delta_signals = {}
        if score_breakdown:
            prev = previous_scores.get(tracking_id)
            if prev:
                score_delta = score_breakdown["composite"] - prev["composite"]
                delta_signals = {
                    "emotion": score_breakdown.get("emotion_score", 0) - prev.get("emotion_score", 0),
                    "attention": score_breakdown.get("attention_score", 0) - prev.get("attention_score", 0),
                    "presence": score_breakdown.get("presence_score", 0) - prev.get("presence_score", 0),
                    "responsiveness": score_breakdown.get("responsiveness_score", 0) - prev.get("responsiveness_score", 0),
                }
            previous_scores[tracking_id] = dict(score_breakdown)

        signal_scores = None
        if score_breakdown:
            signal_scores = {
                "emotion": score_breakdown.get("emotion_score", 0),
                "attention": score_breakdown.get("attention_score", 0),
                "presence": score_breakdown.get("presence_score", 0),
                "responsiveness": score_breakdown.get("responsiveness_score", 0),
                "gaze": score_breakdown.get("gaze_score", 0),
                "head_movement": score_breakdown.get("head_movement_score", 0),
                "blink": score_breakdown.get("blink_score", 0),
                "proximity": score_breakdown.get("proximity_score", 0),
                "mouth": score_breakdown.get("mouth_score", 0),
                "temporal": score_breakdown.get("temporal_score", 0),
            }

        # Meeting mode: add speaker info and attention-to-speaker
        is_speaking = False
        attention_to_speaker = None
        if meeting_engine.active:
            speaker = meeting_engine.get_current_speaker()
            if speaker and speaker["person_id"] == tracking_id:
                is_speaking = True
            attention_to_speaker = round(
                meeting_engine.get_attention_to_speaker(tracking_id), 1
            )

        # Update behavioral engine speaking state after speaker detection
        if behavioral_engine is not None and is_speaking:
            bstate = behavioral_engine._get_state(tracking_id)
            if not bstate.is_speaking:
                bstate.is_speaking = True
                bstate.speaking_started = now_ts
            bstate.last_update = now_ts
        elif behavioral_engine is not None:
            bstate = behavioral_engine._get_state(tracking_id)
            if bstate.is_speaking:
                bstate.is_speaking = False
                bstate.last_speaking_ended = now_ts
                bstate.total_speaking_time += now_ts - bstate.speaking_started

        # Get behavioral state for this person
        behavioral_state = None
        if behavioral_engine is not None:
            behavioral_state = behavioral_engine.get_behavioral_state(tracking_id)

        # Override name for pending status
        display_name = tracking_name
        if recognition_status == "pending" and person_id is None:
            display_name = "Identifying..."

        fd = {
            "name": display_name,
            "confidence": confidence,
            "recognition_status": recognition_status,
            "emotion": emotion,
            "bbox": bbox,
            "alert": alert,
            "recognized": person_id is not None,
            "unknown_id": unknown_id,
            "engagement_score": engagement_score,
            "score_breakdown": score_breakdown,
            "signal_scores": signal_scores,
            "score_delta": round(score_delta, 2),
            "delta_signals": delta_signals,
            "is_speaking": is_speaking,
            "attention_to_speaker": attention_to_speaker,
            "behavioral": behavioral_state,
        }
        face_data.append(fd)

    # ── Batched behavioral engine update ─────────────────────────────────
    # Pre-compute all face positions once, then update all persons
    if behavioral_engine is not None and face_results:
        all_positions = {}
        for fr2 in face_results:
            b2 = fr2["bbox"]
            pid2 = fr2.get("person_id") or fr2.get("_tracking_id", 0)
            all_positions[pid2] = ((b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0)

        now_ts = time.time()
        for fr in face_results:
            bbox = fr["bbox"]
            landmarks = fr.get("landmarks")
            landmark_count = fr.get("landmark_count", 0)
            head_pose = fr.get("head_pose")
            pid = fr.get("person_id")
            # Resolve tracking_id the same way as above
            if pid is not None:
                tid = pid
                tname = fr.get("name", "Unknown")
            else:
                cx = (bbox[0] + bbox[2]) // 2
                cy = (bbox[1] + bbox[3]) // 2
                # Find in unknown map by closest bbox
                tid = None
                for k, entry in _unknown_id_map.items():
                    iou = compute_iou(bbox, entry["bbox"])
                    if iou >= 0.3:
                        tid = entry["unknown_id"]
                        break
                if tid is None:
                    tid = pid or 0
                tname = "Unknown"

            behavioral_engine.update(
                person_id=tid,
                name=tname,
                landmarks_106=landmarks if landmark_count == 106 else None,
                head_pose=head_pose,
                bbox=bbox,
                face_det_score=1.0,
                is_speaking=False,
                timestamp=now_ts,
                all_face_positions=all_positions,
            )

    class_avg = engagement_engine.get_class_average()
    return face_data, class_avg


# ── WebSocket: Client Camera Processing ───────────────────────────────────────
@app.websocket("/ws/process")
async def websocket_process(websocket: WebSocket):
    """Receives base64 JPEG frames from browser camera, returns JSON annotations."""
    await websocket.accept()
    global _frame_counter

    try:
        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)
            frame_b64 = data.get("frame")
            if not frame_b64:
                continue

            try:
                jpg_bytes = base64.b64decode(frame_b64)
                nparr = np.frombuffer(jpg_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue
            except Exception:
                continue

            _frame_counter += 1
            fc = _frame_counter

            # Adaptive frame skip: skip processing when behind
            if _adaptive_skip > 1 and fc % _adaptive_skip != 0:
                continue

            face_data, class_avg = await _process_and_score(frame, fc)

            response = {
                "faces": face_data,
                "class_average": class_avg,
                "session_active": current_session_id is not None,
                "meeting_mode": meeting_engine.active,
            }

            # Include meeting data if active
            if meeting_engine.active:
                response["speaker"] = meeting_engine.get_current_speaker()
                response["recent_utterances"] = transcription_engine.get_recent_utterances(3)

            await websocket.send_text(json.dumps(response))

    except WebSocketDisconnect:
        pass


# ── WebSocket: Binary Client Camera Processing ────────────────────────────────
@app.websocket("/ws/process-bin")
async def websocket_process_bin(websocket: WebSocket):
    """Receives raw binary JPEG bytes from browser camera, returns JSON annotations.

    ~33% less bandwidth than base64 JSON. Send raw JPEG bytes as a binary
    WebSocket message; receive JSON text response (same format as /ws/process).
    """
    await websocket.accept()
    global _frame_counter

    try:
        while True:
            jpg_bytes = await websocket.receive_bytes()
            if not jpg_bytes:
                continue

            try:
                nparr = np.frombuffer(jpg_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue
            except Exception:
                continue

            _frame_counter += 1
            fc = _frame_counter

            # Adaptive frame skip: skip processing when behind
            if _adaptive_skip > 1 and fc % _adaptive_skip != 0:
                continue

            face_data, class_avg = await _process_and_score(frame, fc)

            response = {
                "faces": face_data,
                "class_average": class_avg,
                "session_active": current_session_id is not None,
                "meeting_mode": meeting_engine.active,
            }

            # Include meeting data if active
            if meeting_engine.active:
                response["speaker"] = meeting_engine.get_current_speaker()
                response["recent_utterances"] = transcription_engine.get_recent_utterances(3)

            await websocket.send_text(json.dumps(response))

    except WebSocketDisconnect:
        pass


# ── WebSocket Camera Feed (legacy) ───────────────────────────────────────────
@app.websocket("/ws/camera")
async def websocket_camera(websocket: WebSocket):
    await websocket.accept()
    global _frame_counter

    try:
        while True:
            await asyncio.sleep(0.065)
            with camera_lock:
                frame = camera_frame.copy() if camera_frame is not None else None

            if frame is None:
                await websocket.send_text(json.dumps({"frame": None, "faces": [], "class_average": 0}))
                continue

            _frame_counter += 1
            fc = _frame_counter

            face_data, class_avg = await _process_and_score(frame, fc)

            _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            frame_b64 = base64.b64encode(buffer).decode()

            await websocket.send_text(json.dumps({
                "frame": frame_b64,
                "faces": face_data,
                "class_average": class_avg,
                "meeting_mode": meeting_engine.active,
            }))

    except WebSocketDisconnect:
        pass


# ── WebSocket for Dashboard ──────────────────────────────────────────────────
@app.websocket("/ws/dashboard")
async def websocket_dashboard(websocket: WebSocket):
    await websocket.accept()
    last_event_ts = 0.0

    try:
        while True:
            await asyncio.sleep(1.0)

            with enrolled_cache_lock:
                enrolled = list(enrolled_cache)
            name_map = {pid: name for pid, name, _ in enrolled}

            events = engagement_engine.get_events(since=last_event_ts)
            if events:
                last_event_ts = events[-1]["timestamp"]

            summaries = {}
            for pid in engagement_engine._scores:
                name = name_map.get(pid, f"Person {pid}")
                summary = engagement_engine.get_person_summary(pid)
                summary["name"] = name
                summary["person_id"] = pid
                summaries[pid] = summary

            timelines = {}
            for pid, data in engagement_engine.get_all_timelines().items():
                timelines[pid] = {
                    "name": name_map.get(pid, f"Person {pid}"),
                    "data": data[-120:],
                }

            alerts = engagement_engine.get_active_alerts()

            await websocket.send_text(json.dumps({
                "events": events,
                "summaries": summaries,
                "timelines": timelines,
                "alerts": alerts,
                "class_average": engagement_engine.get_class_average(),
                "meeting_mode": meeting_engine.active,
            }))

    except WebSocketDisconnect:
        pass


# ── WebSocket for Meeting Mode ───────────────────────────────────────────────
@app.websocket("/ws/meeting")
async def websocket_meeting(websocket: WebSocket):
    """Real-time meeting data: speaker, transcript, reactions, key moments."""
    await websocket.accept()

    try:
        while True:
            await asyncio.sleep(1.0)

            if not meeting_engine.active:
                await websocket.send_text(json.dumps({"active": False}))
                continue

            data = {
                "active": True,
                "speaker": meeting_engine.get_current_speaker(),
                "recent_utterances": transcription_engine.get_recent_utterances(10),
                "attention_scores": meeting_engine.get_all_attention_scores(),
                "key_moments": meeting_engine.get_key_moments(20),
                "reactions": meeting_engine.get_reactions(20),
                "speaker_turns": meeting_engine.get_speaker_turns()[-10:],
            }

            await websocket.send_text(json.dumps(data))

    except WebSocketDisconnect:
        pass


# ══════════════════════════════════════════════════════════════════════════════
#  NLP API
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/nlp/sentiment")
async def nlp_sentiment():
    if nlp_engine is None:
        return []
    return nlp_engine.get_sentiment_timeline()


@app.get("/api/nlp/keywords")
async def nlp_keywords():
    if nlp_engine is None:
        return []
    return nlp_engine.get_keyword_alerts()


@app.get("/api/nlp/questions")
async def nlp_questions():
    if nlp_engine is None:
        return []
    return nlp_engine.get_unanswered_questions()


@app.get("/api/nlp/topics")
async def nlp_topics():
    if nlp_engine is None:
        return []
    return nlp_engine.get_topic_segments()


@app.get("/api/nlp/mismatches")
async def nlp_mismatches():
    if nlp_engine is None:
        return []
    return nlp_engine.get_mismatch_alerts()


@app.get("/api/nlp/summary")
async def nlp_summary():
    if nlp_engine is None:
        return {}
    return nlp_engine.get_meeting_nlp_summary()


# ══════════════════════════════════════════════════════════════════════════════
#  FACE IDENTIFICATION API
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/face-id/results")
async def face_id_results():
    if face_id_pipeline is None:
        return {}
    return face_id_pipeline.get_all_identifications()


@app.get("/api/face-id/result/{track_id}")
async def face_id_result(track_id: int):
    if face_id_pipeline is None:
        return {}
    result = face_id_pipeline.get_identification(track_id)
    if result is None:
        raise HTTPException(status_code=404, detail="No identification for this track")
    return result


class IdentifyRequest(BaseModel):
    track_id: int
    name: str
    employer: Optional[str] = ""
    linkedin_url: Optional[str] = ""


@app.post("/api/face-id/identify")
async def face_id_identify(body: IdentifyRequest):
    if face_id_pipeline is None:
        raise HTTPException(status_code=503, detail="Face ID pipeline not initialized")
    success = face_id_pipeline.set_identity(
        body.track_id, body.name, body.employer or "", body.linkedin_url or ""
    )
    if not success:
        raise HTTPException(status_code=404, detail="Track ID not found")
    return {"message": "Identity assigned", "track_id": body.track_id, "name": body.name}


@app.get("/api/face-id/unknowns")
async def face_id_unknowns():
    if face_id_pipeline is None:
        return []
    return face_id_pipeline.get_unknown_faces()


@app.post("/api/face-id/search")
async def face_id_search(photo: UploadFile = File(...)):
    """Upload a face image and search for identity using SerpAPI Google Lens + GPT-4o."""
    if face_id_pipeline is None:
        raise HTTPException(status_code=503, detail="Face ID pipeline not initialized")
    image_bytes = await photo.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image")
    result = await face_id_pipeline.search_face_direct(image_bytes)
    return result.to_dict()


# ══════════════════════════════════════════════════════════════════════════════
#  TACTICAL WEBSOCKET
# ══════════════════════════════════════════════════════════════════════════════

@app.websocket("/ws/tactical")
async def websocket_tactical(websocket: WebSocket):
    """Real-time tactical intelligence for Yuv private dashboard.

    Sends data in the same format as the REST endpoints so the tactical HUD
    can consume it directly. The HUD expects behavioral_states as a flat dict
    of {person_id: {name, agreement, confidence, stress, engagement, ...}}.
    """
    await websocket.accept()
    try:
        while True:
            await asyncio.sleep(2.0)

            # Build behavioral_states in the HUD-compatible format
            # (same logic as the /api/behavioral/state endpoint)
            bs = {}
            if behavioral_engine is not None:
                for pid, name in behavioral_engine._person_names.items():
                    raw = behavioral_engine.get_behavioral_state(pid)
                    flags = raw.get("behavioral_flags", [])

                    eng_score = 0.0
                    if engagement_engine is not None and pid in engagement_engine._scores:
                        eng_score = engagement_engine._scores[pid].get("composite", 0.0)

                    last_signal = ""
                    if flags:
                        last_signal = flags[-1].replace("_", " ").title()

                    mirroring = 0.0
                    if behavioral_engine._mirror_scores:
                        mirror_vals = [
                            v for (a, b), v in behavioral_engine._mirror_scores.items()
                            if a == pid or b == pid
                        ]
                        if mirror_vals:
                            mirroring = max(mirror_vals)

                    bs[str(pid)] = {
                        "name": name,
                        "agreement": round(raw.get("agreement_score", 50), 1),
                        "confidence": round(raw.get("confidence_score", 50), 1),
                        "stress": round(raw.get("stress_score", 0), 1),
                        "engagement": round(eng_score, 1),
                        "discomfort": round(raw.get("discomfort_score", 0), 1),
                        "skepticism": round(raw.get("skepticism_score", 0), 1),
                        "deception_risk": round(raw.get("deception_risk_score", 0), 1),
                        "flags": flags,
                        "last_signal": last_signal,
                        "genuine_smile": "duchenne_smile" in flags,
                        "nodding": "nodding" in flags,
                        "mirroring": round(mirroring, 3),
                    }

            dynamics = {}
            if behavioral_engine is not None:
                dynamics = behavioral_engine.get_interpersonal_dynamics()

            insights = []
            if behavioral_engine is not None:
                insights = behavioral_engine.generate_insights()

            nlp_data = {}
            if nlp_engine is not None:
                nlp_data = {
                    "sentiment": nlp_engine.get_sentiment_timeline(),
                    "keywords": nlp_engine.get_keyword_alerts(since=time.time() - 60),
                    "questions": nlp_engine.get_unanswered_questions(),
                    "mismatches": nlp_engine.get_mismatch_alerts(),
                }

            transcript = []
            if transcription_engine.is_chunked:
                transcript = transcription_engine.get_recent_utterances(20)

            # meeting_start for the timer
            meeting_start = None
            if meeting_engine.active and hasattr(meeting_engine, '_start_time'):
                from datetime import datetime as dt
                meeting_start = dt.fromtimestamp(meeting_engine._start_time).isoformat()

            await websocket.send_text(json.dumps({
                "behavioral_states": bs,
                "dynamics": dynamics,
                "insights": insights,
                "nlp": nlp_data,
                "transcript": transcript,
                "meeting_active": meeting_engine.active,
                "meeting_start": meeting_start,
                "speaker": meeting_engine.get_current_speaker() if meeting_engine.active else None,
            }))
    except WebSocketDisconnect:
        pass


# ── Static Files ──────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
#  DEBUG / PROFILING ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/debug/memory")
async def debug_memory():
    """Return memory usage stats for all major subsystems."""
    try:
        import psutil
    except ImportError:
        psutil = None
    gc.collect()

    mem_rss = 0
    mem_vms = 0
    if psutil:
        process = psutil.Process()
        mem_info = process.memory_info()
        mem_rss = mem_info.rss
        mem_vms = mem_info.vms

    # Per-engine detailed sizes
    engagement_detail = {}
    if engagement_engine:
        engagement_detail = {
            "students": len(engagement_engine._students),
            "scores": len(engagement_engine._scores),
            "events": len(engagement_engine._events),
            "timelines": sum(len(tl) for tl in engagement_engine._timeline.values()),
        }

    behavioral_detail = {}
    if behavioral_engine:
        behavioral_detail = {
            "persons": len(behavioral_engine._person_state),
            "gaze_matrix_pairs": len(behavioral_engine._gaze_matrix),
            "insight_events": len(behavioral_engine._insight_events),
            "contagion_events": len(behavioral_engine._contagion_events),
        }

    meeting_detail = {}
    if meeting_engine:
        meeting_detail = {
            "active": meeting_engine.active,
            "speaker_turns": len(meeting_engine._speaker_turns),
            "reactions": len(meeting_engine._reactions),
            "key_moments": len(meeting_engine._key_moments),
            "mouth_histories": sum(len(d) for d in meeting_engine._mouth_history.values()),
        }

    return {
        "process_rss_mb": round(mem_rss / 1024 / 1024, 1),
        "process_vms_mb": round(mem_vms / 1024 / 1024, 1),
        "cached_detections": len(_cached_detections),
        "cached_identities": len(_cached_identities),
        "unknown_tracks": len(_unknown_id_map),
        "emotion_history_entries": sum(len(v) for v in emotion_history.values()),
        "emotion_history_persons": len(emotion_history),
        "engagement_engine": engagement_detail,
        "behavioral_engine": behavioral_detail,
        "meeting_engine": meeting_detail,
        "nlp_utterances": len(nlp_engine._utterances) if nlp_engine and hasattr(nlp_engine, '_utterances') else 0,
        "gc_counts": gc.get_count(),
    }


@app.get("/api/debug/perf")
async def debug_perf():
    """Return performance stats: avg frame time, adaptive skip, fps estimate."""
    avg_time = sum(_frame_timing) / max(len(_frame_timing), 1)
    avg_ms = round(avg_time * 1000, 1)
    return {
        "avg_frame_ms": avg_ms,
        "adaptive_skip": _adaptive_skip,
        "frame_counter": _frame_counter,
        "fps_estimate": round(1000 / max(avg_ms, 0.1), 1),
    }


_server_start_time = time.time()


@app.get("/api/debug/status")
async def debug_status():
    """Comprehensive system status for performance monitoring."""
    try:
        import psutil
    except ImportError:
        psutil = None

    now = time.time()
    uptime = now - _server_start_time

    # Frame processing rate
    avg_frame_time = sum(_frame_timing) / max(len(_frame_timing), 1)
    fps = round(1.0 / max(avg_frame_time, 0.001), 1) if _frame_timing else 0.0

    # Memory
    mem_rss = 0
    mem_vms = 0
    mem_pct = 0.0
    if psutil:
        process = psutil.Process()
        mem_info = process.memory_info()
        mem_rss = mem_info.rss
        mem_vms = mem_info.vms
        mem_pct = process.memory_percent()

    # Tracked persons
    tracked_persons = 0
    person_names = {}
    if engagement_engine:
        tracked_persons = len(engagement_engine._scores)
    if behavioral_engine:
        person_names = dict(behavioral_engine._person_names)

    # Behavioral calibration status
    calibration = {}
    if behavioral_engine:
        for pid, state in behavioral_engine._person_state.items():
            name = behavioral_engine._person_names.get(pid, f"Person {pid}")
            calibration[str(pid)] = {
                "name": name,
                "samples": state.baseline_samples,
                "fast_calibrated": state.baseline_samples >= 30,
                "fully_calibrated": state.baseline_samples >= 90,
            }

    # Active sessions
    active_sessions = []
    if current_session_id is not None:
        active_sessions.append({
            "session_id": current_session_id,
            "mode": current_mode,
        })

    return {
        "uptime_seconds": round(uptime, 1),
        "uptime_human": f"{int(uptime // 3600)}h {int((uptime % 3600) // 60)}m {int(uptime % 60)}s",
        "tracked_persons": tracked_persons,
        "person_names": person_names,
        "frame_processing": {
            "total_frames": _frame_counter,
            "fps": fps,
            "avg_frame_ms": round(avg_frame_time * 1000, 1),
            "adaptive_skip": _adaptive_skip,
        },
        "memory": {
            "rss_mb": round(mem_rss / 1024 / 1024, 1),
            "vms_mb": round(mem_vms / 1024 / 1024, 1),
            "pct": round(mem_pct, 1),
        },
        "active_sessions": active_sessions,
        "meeting_mode": {
            "active": meeting_engine.active if meeting_engine else False,
            "current_speaker": meeting_engine.get_current_speaker() if meeting_engine and meeting_engine.active else None,
            "speaker_turns": len(meeting_engine._speaker_turns) if meeting_engine else 0,
        },
        "behavioral_calibration": calibration,
        "camera": {
            "available": camera_available,
            "running": camera_running,
        },
        "engines": {
            "face_engine": face_engine is not None,
            "expression_engine": expr_engine is not None,
            "engagement_engine": engagement_engine is not None,
            "behavioral_engine": behavioral_engine is not None,
            "meeting_engine": meeting_engine is not None,
            "transcription_engine": transcription_engine is not None,
            "nlp_engine": nlp_engine is not None,
            "face_id_pipeline": face_id_pipeline is not None,
        },
    }


# ── Static Files ──────────────────────────────────────────────────────────────
app.mount("/data", StaticFiles(directory="data"), name="data")
app.mount("/", StaticFiles(directory="static", html=True), name="static")
