"""
Research-backed real-time engagement scoring engine for classroom monitoring.

Computes a 0-100 engagement score per student using eight behavioral signals
derived from academic research on classroom engagement detection:

  - Gaze Direction (20%): head yaw/pitch indicating looking at board vs away
  - Head Movement (15%): nodding=comprehension, shaking=confusion, still=focus
  - Blink Rate (10%): EAR-based fatigue/focus detection
  - Face Proximity (10%): leaning forward=engaged, leaning back=disengaged
  - Mouth State (5%): open mouth=surprise/confusion, talking=participating
  - Emotion Valence (20%): weighted emotional state
  - Presence (10%): detection frequency over sliding window
  - Temporal Stability (10%): sustained attention vs fluctuating

Research sources:
  - Thomas & Jayagopi 2017 "Predicting student engagement using facial behavioral cues"
  - Whitehill et al. 2014 "The Faces of Engagement"
  - PMC 2022 "Assessing student engagement from facial behavior in on-line learning"
  - Soukupova & Cech 2016 "Eye Aspect Ratio for blink detection"
  - MDPI 2025 "Classroom Behavior Recognition Using Computer Vision"
"""

import math
import time
from collections import deque
from typing import Optional

import numpy as np


# ── Signal Weights (research-backed, documented in SCORING.md) ──────────
SIGNAL_WEIGHTS = {
    "gaze": 0.20,
    "head_movement": 0.15,
    "blink_rate": 0.10,
    "proximity": 0.10,
    "mouth": 0.05,
    "emotion": 0.20,
    "presence": 0.10,
    "temporal": 0.10,
}

# Emotion valence scores
EMOTION_WEIGHTS = {
    "happy": 90,
    "neutral": 60,
    "confused": 40,
    "sad": 20,
    "distracted": 15,
}

# Window durations in seconds
GAZE_WINDOW = 10
HEAD_MOVEMENT_WINDOW = 5
BLINK_WINDOW = 30
PROXIMITY_WINDOW = 20
EMOTION_WINDOW = 30
PRESENCE_WINDOW = 60
TEMPORAL_WINDOW = 30

# EAR threshold for blink detection (Soukupova & Cech 2016)
EAR_BLINK_THRESHOLD = 0.21
# Normal blink rate: 15-20/min. Below 10 = focused, above 25 = fatigued
NORMAL_BLINK_RATE = 17  # blinks/min


class _StudentState:
    """Internal per-student rolling state with rich behavioral tracking."""

    def __init__(self):
        # (timestamp, pitch, yaw, roll)
        self.head_poses: deque = deque()
        # (timestamp, emotion_str)
        self.emotions: deque = deque()
        # timestamps of detections
        self.presences: deque = deque()
        # (timestamp, bbox_area) for proximity tracking
        self.face_sizes: deque = deque()
        # (timestamp, ear_value) for blink detection
        self.ear_values: deque = deque()
        # (timestamp, is_blink_frame) for blink counting
        self.blinks: deque = deque()
        # (timestamp, mouth_aspect_ratio)
        self.mouth_states: deque = deque()
        # (timestamp, composite_score) for temporal stability
        self.score_history: deque = deque()
        # Running state for blink detection
        self._ear_below_threshold = False
        self._blink_start = 0.0
        # Baseline face size (set from first observations)
        self.baseline_face_size: float = 0.0
        self._face_size_samples: int = 0

    def prune(self, now: float):
        """Remove entries outside their respective windows."""
        def _prune_deque(d, window):
            cutoff = now - window
            while d and d[0][0] < cutoff:
                d.popleft()

        _prune_deque(self.head_poses, max(GAZE_WINDOW, HEAD_MOVEMENT_WINDOW))
        _prune_deque(self.emotions, EMOTION_WINDOW)
        _prune_deque(self.face_sizes, PROXIMITY_WINDOW)
        _prune_deque(self.ear_values, BLINK_WINDOW)
        _prune_deque(self.blinks, BLINK_WINDOW)
        _prune_deque(self.mouth_states, GAZE_WINDOW)
        _prune_deque(self.score_history, TEMPORAL_WINDOW)

        presence_cutoff = now - PRESENCE_WINDOW
        while self.presences and self.presences[0] < presence_cutoff:
            self.presences.popleft()


class EngagementEngine:
    """Computes research-backed real-time engagement scores (0-100) per student."""

    def __init__(self):
        self._students: dict[int, _StudentState] = {}
        self._scores: dict[int, dict[str, float]] = {}
        # Event log for dashboard
        self._events: deque = deque(maxlen=500)
        # Per-person event tracking for cooldowns
        self._last_event_time: dict[int, dict[str, float]] = {}
        # Per-person timeline data
        self._timeline: dict[int, deque] = {}

    def _get_state(self, person_id: int) -> _StudentState:
        if person_id not in self._students:
            self._students[person_id] = _StudentState()
        return self._students[person_id]

    # ── Eye Aspect Ratio computation ──────────────────────────────────

    @staticmethod
    def compute_ear(landmarks, landmark_count: int) -> Optional[float]:
        """
        Compute Eye Aspect Ratio from landmarks.
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
        Reference: Soukupova & Cech 2016
        """
        if landmarks is None or landmark_count < 68:
            return None

        try:
            pts = np.array(landmarks)

            if landmark_count >= 106:
                # InsightFace 106-point landmarks
                # Left eye: 33-41, Right eye: 87-95 (approx)
                # Use 5-point eye landmarks from kps if available
                # For 106-point: left eye corners ~35,39, top/bottom ~37,41,36,40
                left_eye = pts[[35, 36, 37, 39, 40, 41]]
                right_eye = pts[[89, 90, 91, 93, 94, 95]]
            else:
                # Standard 68-point landmarks
                # Left eye: points 36-41, Right eye: points 42-47
                left_eye = pts[36:42]
                right_eye = pts[42:48]

            def _eye_ear(eye):
                if len(eye) < 6:
                    return 0.3  # default open
                # Vertical distances
                v1 = np.linalg.norm(eye[1] - eye[5])
                v2 = np.linalg.norm(eye[2] - eye[4])
                # Horizontal distance
                h = np.linalg.norm(eye[0] - eye[3])
                if h < 1e-6:
                    return 0.3
                return (v1 + v2) / (2.0 * h)

            left_ear = _eye_ear(left_eye[:, :2] if left_eye.shape[1] > 2 else left_eye)
            right_ear = _eye_ear(right_eye[:, :2] if right_eye.shape[1] > 2 else right_eye)
            return (left_ear + right_ear) / 2.0
        except Exception:
            return None

    @staticmethod
    def compute_mouth_ratio(landmarks, landmark_count: int) -> Optional[float]:
        """Compute mouth aspect ratio from landmarks."""
        if landmarks is None or landmark_count < 68:
            return None
        try:
            pts = np.array(landmarks)
            if landmark_count >= 106:
                # 106-point: outer mouth ~52-63, inner mouth ~64-75
                top = pts[62][:2] if pts.shape[1] > 2 else pts[62]
                bottom = pts[66][:2] if pts.shape[1] > 2 else pts[66]
                left = pts[52][:2] if pts.shape[1] > 2 else pts[52]
                right = pts[58][:2] if pts.shape[1] > 2 else pts[58]
            else:
                # 68-point: mouth outer 48-59, inner 60-67
                top = pts[62][:2] if pts.shape[1] > 2 else pts[62]
                bottom = pts[66][:2] if pts.shape[1] > 2 else pts[66]
                left = pts[60][:2] if pts.shape[1] > 2 else pts[60]
                right = pts[64][:2] if pts.shape[1] > 2 else pts[64]

            v = np.linalg.norm(top - bottom)
            h = np.linalg.norm(left - right)
            if h < 1e-6:
                return 0.0
            return v / h
        except Exception:
            return None

    # ── Signal Computations ──────────────────────────────────────────

    def _compute_gaze(self, state: _StudentState, now: float) -> float:
        """
        Gaze direction from head pose.
        Looking straight (yaw~0, pitch~0) = 100.
        Yaw > 25° = looking away. Pitch < -15° = looking down (phone).
        Based on: Thomas & Jayagopi 2017, PMC 2022.
        """
        cutoff = now - GAZE_WINDOW
        recent = [(t, p, y, r) for t, p, y, r in state.head_poses if t >= cutoff]
        if not recent:
            return 50.0

        scores = []
        for _, pitch, yaw, roll in recent:
            # Base: yaw penalty (looking sideways)
            yaw_penalty = min(abs(yaw) * 3.0, 80)  # More aggressive yaw penalty

            # Pitch penalty — looking down a lot = phone
            # Mild downward (0 to -15°) is OK (reading notes)
            # Strong downward (< -25°) is bad (phone)
            if pitch < -25:
                pitch_penalty = min(abs(pitch + 25) * 2.5, 50)
            elif pitch < -15:
                pitch_penalty = min(abs(pitch + 15) * 1.0, 15)
            else:
                pitch_penalty = min(abs(pitch) * 1.0, 20)

            score = max(0, 100 - yaw_penalty - pitch_penalty)
            scores.append(score)

        return sum(scores) / len(scores)

    def _compute_head_movement(self, state: _StudentState, now: float) -> float:
        """
        Detect head movement patterns.
        - Nodding (pitch oscillation) = comprehension → high score
        - Shaking (yaw oscillation) = disagreement/confusion → lower score
        - Still = focused → moderate-high score
        - Excessive movement = fidgeting → low score
        Based on: Chen 2015 "Head Nod Detection"
        """
        cutoff = now - HEAD_MOVEMENT_WINDOW
        recent = [(t, p, y, r) for t, p, y, r in state.head_poses if t >= cutoff]
        if len(recent) < 4:
            return 60.0

        pitches = [p for _, p, _, _ in recent]
        yaws = [y for _, _, y, _ in recent]

        # Compute movement magnitude
        pitch_diffs = [abs(pitches[i] - pitches[i-1]) for i in range(1, len(pitches))]
        yaw_diffs = [abs(yaws[i] - yaws[i-1]) for i in range(1, len(yaws))]
        avg_pitch_movement = sum(pitch_diffs) / len(pitch_diffs) if pitch_diffs else 0
        avg_yaw_movement = sum(yaw_diffs) / len(yaw_diffs) if yaw_diffs else 0
        total_movement = avg_pitch_movement + avg_yaw_movement

        # Detect nodding: pitch oscillates, yaw relatively stable
        nod_detected = avg_pitch_movement > 2.0 and avg_yaw_movement < 3.0
        # Detect shaking: yaw oscillates, pitch relatively stable
        shake_detected = avg_yaw_movement > 3.0 and avg_pitch_movement < 2.0

        if nod_detected:
            return 85.0  # Nodding = comprehension
        elif shake_detected:
            return 40.0  # Shaking = confusion/disagreement
        elif total_movement < 1.5:
            return 75.0  # Still = focused
        elif total_movement < 5.0:
            return 60.0  # Normal movement
        else:
            return 30.0  # Excessive fidgeting

    def _compute_blink_rate(self, state: _StudentState, now: float) -> float:
        """
        Blink rate estimation from EAR.
        Normal: 15-20 blinks/min.
        Low (<10/min) = hyperfocused or staring (good short-term, fatigue long-term)
        High (>25/min) = fatigued/bored
        Based on: Soukupova & Cech 2016, ScienceDirect 2022
        """
        cutoff = now - BLINK_WINDOW
        recent_blinks = [(t, b) for t, b in state.blinks if t >= cutoff and b]
        blink_count = len(recent_blinks)

        # Extrapolate to blinks per minute
        window_duration = min(BLINK_WINDOW, now - (state.blinks[0][0] if state.blinks else now))
        if window_duration < 5:
            return 70.0  # Not enough data

        blinks_per_min = (blink_count / window_duration) * 60

        if 10 <= blinks_per_min <= 22:
            return 80.0  # Normal range = engaged
        elif blinks_per_min < 10:
            return 70.0  # Hyperfocused (or staring) — slightly lower
        elif blinks_per_min <= 30:
            return 50.0  # Elevated = some fatigue
        else:
            return 25.0  # Very high = fatigued/drowsy

    def _compute_proximity(self, state: _StudentState, now: float) -> float:
        """
        Face proximity/size change indicates leaning in (engaged) vs back (disengaged).
        Based on: MDPI 2025 classroom behavior recognition
        """
        cutoff = now - PROXIMITY_WINDOW
        recent = [(t, s) for t, s in state.face_sizes if t >= cutoff]
        if len(recent) < 3:
            return 60.0

        current_size = recent[-1][1]
        baseline = state.baseline_face_size

        if baseline <= 0:
            return 60.0

        ratio = current_size / baseline

        if ratio > 1.15:
            return 90.0  # Leaning forward significantly
        elif ratio > 1.05:
            return 75.0  # Slightly forward
        elif ratio > 0.92:
            return 60.0  # Normal position
        elif ratio > 0.8:
            return 40.0  # Leaning back
        else:
            return 20.0  # Far away / very disengaged

    def _compute_mouth(self, state: _StudentState, now: float) -> float:
        """
        Mouth state: open = surprise/question, talking = participation.
        Based on: facial behavior research
        """
        cutoff = now - GAZE_WINDOW
        recent = [(t, m) for t, m in state.mouth_states if t >= cutoff]
        if not recent:
            return 60.0

        avg_ratio = sum(m for _, m in recent) / len(recent)
        # Count frames with open mouth
        open_frames = sum(1 for _, m in recent if m > 0.4)
        open_ratio = open_frames / len(recent)

        if open_ratio > 0.5:
            return 75.0  # Talking / asking questions
        elif open_ratio > 0.2:
            return 65.0  # Some vocal participation
        elif avg_ratio > 0.5:
            return 55.0  # Mouth open (surprise/confusion)
        else:
            return 60.0  # Closed mouth (neutral)

    def _compute_emotion(self, state: _StudentState, now: float) -> float:
        """Weighted average of emotions in the 30s window."""
        cutoff = now - EMOTION_WINDOW
        recent = [(t, e) for t, e in state.emotions if t >= cutoff]
        if not recent:
            return 50.0

        total_score = sum(EMOTION_WEIGHTS.get(e, 50) for _, e in recent)
        return total_score / len(recent)

    def _compute_presence(self, state: _StudentState, now: float) -> float:
        """Ratio of 1-second buckets with detections over 60s window."""
        if not state.presences:
            return 0.0
        window_start = now - PRESENCE_WINDOW
        buckets: set = set()
        for ts in state.presences:
            buckets.add(int(ts - window_start))
        total_buckets = PRESENCE_WINDOW
        return (len(buckets) / total_buckets) * 100

    def _compute_temporal(self, state: _StudentState, now: float) -> float:
        """
        Temporal stability of engagement.
        Sustained high engagement = bonus.
        Rapidly dropping = penalty.
        """
        cutoff = now - TEMPORAL_WINDOW
        recent = [(t, s) for t, s in state.score_history if t >= cutoff]
        if len(recent) < 3:
            return 60.0

        scores = [s for _, s in recent]
        avg = sum(scores) / len(scores)

        # Standard deviation
        variance = sum((s - avg) ** 2 for s in scores) / len(scores)
        std = variance ** 0.5

        # Trend: compare first half vs second half
        mid = len(scores) // 2
        first_half_avg = sum(scores[:mid]) / mid if mid > 0 else avg
        second_half_avg = sum(scores[mid:]) / (len(scores) - mid) if len(scores) > mid else avg
        trend = second_half_avg - first_half_avg

        # Low variance + high average = sustained attention
        if std < 8 and avg > 60:
            return 85.0
        elif std < 8 and avg <= 60:
            return 50.0  # Sustained disengagement
        elif trend > 10:
            return 75.0  # Improving
        elif trend < -10:
            return 35.0  # Declining
        else:
            return 60.0  # Normal fluctuation

    # ── Event Detection ──────────────────────────────────────────────

    def _detect_events(self, person_id: int, name: str, state: _StudentState,
                       scores: dict, now: float):
        """Detect notable events for the dashboard event log."""
        if person_id not in self._last_event_time:
            self._last_event_time[person_id] = {}
        cooldowns = self._last_event_time[person_id]

        def _emit(event_type: str, icon: str, message: str, severity: str = "info"):
            cooldown = cooldowns.get(event_type, 0)
            if now - cooldown < 15:  # 15-second cooldown per event type per person
                return
            cooldowns[event_type] = now
            self._events.append({
                "timestamp": now,
                "person_id": person_id,
                "name": name,
                "type": event_type,
                "icon": icon,
                "message": message,
                "severity": severity,
                "scores": dict(scores),
            })

        # Not paying attention (looking away)
        if scores.get("gaze_score", 100) < 30:
            # Check how long they've been looking away
            recent_gaze = [(t, p, y, r) for t, p, y, r in state.head_poses
                           if t >= now - 8]
            if len(recent_gaze) > 3:
                avg_yaw = sum(abs(y) for _, _, y, _ in recent_gaze) / len(recent_gaze)
                if avg_yaw > 25:
                    duration = int(now - recent_gaze[0][0])
                    _emit("looking_away", "⚠️", f"not paying attention (looking away {duration}s)", "warning")

        # Phone detection (looking down)
        recent_poses = [(t, p, y, r) for t, p, y, r in state.head_poses if t >= now - 5]
        if len(recent_poses) > 3:
            avg_pitch = sum(p for _, p, _, _ in recent_poses) / len(recent_poses)
            if avg_pitch < -25:
                _emit("phone", "📵", "distracted (looking down, possible phone)", "danger")

        # Confused (furrowed brow + head tilt or confused emotion sustained)
        recent_emotions = [(t, e) for t, e in state.emotions if t >= now - 12]
        confused_ratio = sum(1 for _, e in recent_emotions if e == "confused") / max(len(recent_emotions), 1)
        if confused_ratio > 0.6:
            _emit("confused", "😕", "confused (sustained confused expression)", "warning")

        # Disengaged (leaning back + low scores)
        if scores.get("proximity_score", 60) < 35 and scores.get("composite", 50) < 40:
            _emit("disengaged", "😴", "disengaged (leaning back, low engagement)", "warning")

        # Fatigue (high blink rate)
        if scores.get("blink_score", 70) < 30:
            _emit("fatigued", "😴", "fatigued (elevated blink rate)", "info")

        # Fidgeting (excessive head movement)
        if scores.get("head_movement_score", 60) < 35:
            _emit("fidgeting", "🔄", "fidgeting (excessive movement)", "info")

        # Positive: highly engaged
        if scores.get("composite", 0) > 85:
            _emit("highly_engaged", "🌟", "highly engaged", "positive")

    # ── Public API ──────────────────────────────────────────────────

    def update(
        self,
        person_id: int,
        name: str,
        emotion: str,
        head_pose: Optional[list],
        bbox: Optional[list],
        landmarks: Optional[list],
        landmark_count: int,
        timestamp: float,
    ) -> float:
        """
        Ingest a new observation and return the updated composite score.
        """
        state = self._get_state(person_id)

        # Record emotion
        state.emotions.append((timestamp, emotion))

        # Record head pose
        if head_pose is not None:
            pitch, yaw, roll = head_pose
            state.head_poses.append((timestamp, pitch, yaw, roll))

        # Record presence
        state.presences.append(timestamp)

        # Record face size (bbox area for proximity)
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            area = (x2 - x1) * (y2 - y1)
            state.face_sizes.append((timestamp, area))
            # Update baseline (exponential moving average of first 30 samples)
            if state._face_size_samples < 30:
                if state.baseline_face_size <= 0:
                    state.baseline_face_size = area
                else:
                    state.baseline_face_size = state.baseline_face_size * 0.9 + area * 0.1
                state._face_size_samples += 1

        # Compute EAR for blink detection
        ear = self.compute_ear(landmarks, landmark_count)
        if ear is not None:
            state.ear_values.append((timestamp, ear))
            # Blink detection state machine
            if ear < EAR_BLINK_THRESHOLD:
                if not state._ear_below_threshold:
                    state._ear_below_threshold = True
                    state._blink_start = timestamp
            else:
                if state._ear_below_threshold:
                    blink_duration = timestamp - state._blink_start
                    if 0.05 < blink_duration < 0.5:  # Valid blink duration
                        state.blinks.append((timestamp, True))
                    state._ear_below_threshold = False

        # Compute mouth ratio
        mouth_ratio = self.compute_mouth_ratio(landmarks, landmark_count)
        if mouth_ratio is not None:
            state.mouth_states.append((timestamp, mouth_ratio))

        # Prune old data
        state.prune(timestamp)

        # Compute all signals
        gaze_score = self._compute_gaze(state, timestamp)
        head_movement_score = self._compute_head_movement(state, timestamp)
        blink_score = self._compute_blink_rate(state, timestamp)
        proximity_score = self._compute_proximity(state, timestamp)
        mouth_score = self._compute_mouth(state, timestamp)
        emotion_score = self._compute_emotion(state, timestamp)
        presence_score = self._compute_presence(state, timestamp)
        temporal_score = self._compute_temporal(state, timestamp)

        # Composite
        composite = (
            SIGNAL_WEIGHTS["gaze"] * gaze_score
            + SIGNAL_WEIGHTS["head_movement"] * head_movement_score
            + SIGNAL_WEIGHTS["blink_rate"] * blink_score
            + SIGNAL_WEIGHTS["proximity"] * proximity_score
            + SIGNAL_WEIGHTS["mouth"] * mouth_score
            + SIGNAL_WEIGHTS["emotion"] * emotion_score
            + SIGNAL_WEIGHTS["presence"] * presence_score
            + SIGNAL_WEIGHTS["temporal"] * temporal_score
        )
        composite = max(0.0, min(100.0, composite))

        scores = {
            "gaze_score": round(gaze_score, 2),
            "head_movement_score": round(head_movement_score, 2),
            "blink_score": round(blink_score, 2),
            "proximity_score": round(proximity_score, 2),
            "mouth_score": round(mouth_score, 2),
            "emotion_score": round(emotion_score, 2),
            "presence_score": round(presence_score, 2),
            "temporal_score": round(temporal_score, 2),
            "composite": round(composite, 2),
            # Legacy compat
            "attention_score": round(gaze_score, 2),
            "responsiveness_score": round((head_movement_score + temporal_score) / 2, 2),
        }
        self._scores[person_id] = scores

        # Record for temporal analysis
        state.score_history.append((timestamp, composite))

        # Record timeline data
        if person_id not in self._timeline:
            self._timeline[person_id] = deque(maxlen=3600)  # 1 hour at 1/sec
        # Only record once per second
        if not self._timeline[person_id] or timestamp - self._timeline[person_id][-1][0] >= 1.0:
            self._timeline[person_id].append((timestamp, round(composite, 1)))

        # Detect events for dashboard
        self._detect_events(person_id, name, state, scores, timestamp)

        return round(composite, 2)

    def get_score(self, person_id: int) -> float:
        if person_id in self._scores:
            return self._scores[person_id]["composite"]
        return 0.0

    def get_all_scores(self) -> dict:
        return {pid: s["composite"] for pid, s in self._scores.items()}

    def get_class_average(self) -> float:
        if not self._scores:
            return 0.0
        total = sum(s["composite"] for s in self._scores.values())
        return round(total / len(self._scores), 2)

    def get_breakdown(self, person_id: int) -> dict:
        if person_id in self._scores:
            return dict(self._scores[person_id])
        return {
            "gaze_score": 0.0, "head_movement_score": 0.0, "blink_score": 0.0,
            "proximity_score": 0.0, "mouth_score": 0.0, "emotion_score": 0.0,
            "presence_score": 0.0, "temporal_score": 0.0, "composite": 0.0,
            "attention_score": 0.0, "responsiveness_score": 0.0,
        }

    def get_events(self, since: float = 0, limit: int = 100) -> list:
        """Get events for dashboard, optionally filtering by timestamp."""
        events = [e for e in self._events if e["timestamp"] > since]
        return events[-limit:]

    def get_timeline(self, person_id: int) -> list:
        """Get timeline data for a person: [(timestamp, score), ...]"""
        if person_id in self._timeline:
            return list(self._timeline[person_id])
        return []

    def get_all_timelines(self) -> dict:
        """Get all timeline data: {person_id: [(timestamp, score), ...]}"""
        return {pid: list(tl) for pid, tl in self._timeline.items()}

    def get_person_summary(self, person_id: int) -> dict:
        """Get summary data for a person card on the dashboard."""
        scores = self._scores.get(person_id, {})
        events = [e for e in self._events if e["person_id"] == person_id]

        warning_count = sum(1 for e in events if e["severity"] == "warning")
        danger_count = sum(1 for e in events if e["severity"] == "danger")
        positive_count = sum(1 for e in events if e["severity"] == "positive")

        timeline = self.get_timeline(person_id)
        scores_list = [s for _, s in timeline]

        best = max(scores_list) if scores_list else 0
        worst = min(scores_list) if scores_list else 0
        on_task = sum(1 for s in scores_list if s >= 50) / max(len(scores_list), 1) * 100

        return {
            "composite": scores.get("composite", 0),
            "warning_count": warning_count,
            "danger_count": danger_count,
            "positive_count": positive_count,
            "time_on_task": round(on_task, 1),
            "best_score": round(best, 1),
            "worst_score": round(worst, 1),
            "trend": scores_list[-10:] if scores_list else [],
        }

    def get_active_alerts(self) -> list:
        """Get currently active alerts (events in last 30s with warning/danger severity)."""
        now = time.time()
        cutoff = now - 30
        alerts = []
        seen = set()
        for e in reversed(list(self._events)):
            if e["timestamp"] < cutoff:
                break
            if e["severity"] in ("warning", "danger") and e["person_id"] not in seen:
                seen.add(e["person_id"])
                alerts.append(e)
        return alerts

    def get_trend(self, person_id: int) -> str:
        """Returns 'improving', 'stable', or 'declining' based on last 5 minutes of data."""
        timeline = self._timeline.get(person_id)
        if not timeline or len(timeline) < 6:
            return "stable"

        now = timeline[-1][0]
        cutoff = now - 300  # 5 minutes
        recent = [(t, s) for t, s in timeline if t >= cutoff]
        if len(recent) < 6:
            return "stable"

        scores = [s for _, s in recent]
        mid = len(scores) // 2
        first_half = scores[:mid]
        second_half = scores[mid:]

        first_avg = sum(first_half) / len(first_half)
        second_avg = sum(second_half) / len(second_half)
        delta = second_avg - first_avg

        if delta > 5:
            return "improving"
        elif delta < -5:
            return "declining"
        return "stable"

    def get_class_heatmap_data(self, bucket_seconds: float = 30.0) -> dict:
        """Returns time-bucketed engagement data for all students.

        Returns: {
            person_id: {
                "buckets": [{"time": epoch, "score": avg_score}, ...]
            },
            ...
        }
        Suitable for rendering a heatmap visualization.
        """
        result = {}
        for pid, timeline in self._timeline.items():
            if not timeline:
                continue
            result[pid] = {"buckets": self._get_bucketed_averages(pid, bucket_seconds)}
        return result

    def _get_bucketed_averages(self, person_id: int, bucket_seconds: float = 30.0) -> list:
        """Get time-bucketed average scores for a person.

        Returns list of {"time": epoch_float, "score": avg_score} dicts.
        """
        timeline = self._timeline.get(person_id)
        if not timeline:
            return []

        start_time = timeline[0][0]
        end_time = timeline[-1][0]
        if end_time - start_time < 1:
            return [{"time": start_time, "score": timeline[0][1]}]

        buckets = []
        bucket_start = start_time
        while bucket_start < end_time:
            bucket_end = bucket_start + bucket_seconds
            entries = [s for t, s in timeline if bucket_start <= t < bucket_end]
            if entries:
                avg = round(sum(entries) / len(entries), 1)
                buckets.append({"time": round(bucket_start, 1), "score": avg})
            bucket_start = bucket_end

        return buckets

    def get_trend(self, person_id: int) -> str:
        """Get engagement trend for a person: 'improving', 'stable', or 'declining'.
        Based on last 5 minutes of data."""
        timeline = self.get_timeline(person_id)
        if len(timeline) < 10:
            return "stable"

        now = time.time()
        cutoff = now - 300  # 5 minutes
        recent = [(t, s) for t, s in timeline if t >= cutoff]
        if len(recent) < 6:
            return "stable"

        scores = [s for _, s in recent]
        mid = len(scores) // 2
        first_half = sum(scores[:mid]) / mid
        second_half = sum(scores[mid:]) / (len(scores) - mid)
        diff = second_half - first_half

        if diff > 5:
            return "improving"
        elif diff < -5:
            return "declining"
        return "stable"

    def get_class_heatmap_data(self, bucket_seconds: int = 30) -> dict:
        """Get time-bucketed engagement data for all students.
        Returns {person_id: {name: str, buckets: [(bucket_start_ts, avg_score), ...]}}
        Suitable for heatmap visualization."""
        result = {}
        for pid, tl in self._timeline.items():
            if not tl:
                continue
            data_list = list(tl)
            if not data_list:
                continue

            # Bucket the data
            start_ts = data_list[0][0]
            buckets = []
            bucket_start = start_ts
            bucket_scores = []

            for ts, score in data_list:
                if ts >= bucket_start + bucket_seconds:
                    if bucket_scores:
                        avg = sum(bucket_scores) / len(bucket_scores)
                        buckets.append((bucket_start, round(avg, 1)))
                    bucket_start = ts
                    bucket_scores = [score]
                else:
                    bucket_scores.append(score)

            # Last bucket
            if bucket_scores:
                avg = sum(bucket_scores) / len(bucket_scores)
                buckets.append((bucket_start, round(avg, 1)))

            name = "Unknown"
            for s_pid, s_data in self._scores.items():
                if s_pid == pid:
                    break

            result[pid] = {
                "buckets": buckets,
            }

        return result

    def reset(self):
        self._students.clear()
        self._scores.clear()
        self._events.clear()
        self._last_event_time.clear()
        self._timeline.clear()
