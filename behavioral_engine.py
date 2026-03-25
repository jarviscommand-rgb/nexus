"""
Deep behavioral psychology analysis engine for meeting/classroom monitoring.

Extracts psychological signals from InsightFace 106-point facial landmarks,
head pose, and spatial relationships between participants. Detects:

  - Discomfort: lip compression, jaw tension, gaze aversion, freeze response
  - Agreement/Engagement: nodding, leaning forward, mirroring, eyebrow flash
  - Disagreement/Skepticism: head shaking, asymmetric expressions, brow lowering
  - Confidence: sustained eye contact, upright posture, calm expression
  - Stress/Cognitive Load: blink rate changes, micro-expressions, self-touch proxy
  - Interpersonal Dynamics: gaze matrix, validation seeking, dominance, rapport

Called per-frame per-person from the main processing loop. Accumulates data
over time windows and produces behavioral state assessments.

Landmark map (InsightFace 106-point):
  - Left eye: 33-42 (33=outer, 39=inner, 35=upper lid, 40=lower lid)
  - Right eye: 87-96 (87=outer, 93=inner, 89=upper lid, 94=lower lid)
  - Left eyebrow: 43-51, Right eyebrow: 97-105
  - Nose: 72 (tip), 73-82 (bridge/nostrils)
  - Mouth outer: 52-63 (52=left corner, 58=right corner, 55-57=upper lip, 62-64=lower lip)
  - Mouth inner: 64-71
  - Jaw/chin: 0-32 (0=right jaw, 16=chin, 32=left jaw)
"""

import math
import time
from collections import deque
from typing import Optional, List, Dict, Tuple, Any

import numpy as np


# ── Configuration ────────────────────────────────────────────────────────

# Baseline calibration: number of samples to establish per-person baselines
BASELINE_SAMPLES = 90  # ~30s at 3fps
FAST_BASELINE_SAMPLES = 30  # ~10s at 3fps — gives basic detection faster

# Time windows (seconds)
MICRO_EXPRESSION_WINDOW = 0.5   # max duration of a micro-expression
FREEZE_MIN_DURATION = 2.0       # minimum freeze duration to flag
NOD_SHAKE_WINDOW = 3.0          # window for nod/shake frequency detection
EYEBROW_FLASH_DURATION = (0.15, 0.6)  # min/max seconds for eyebrow flash
GAZE_AVERSION_THRESHOLD = 0.5  # max seconds for sudden gaze shift
MIRROR_WINDOW = 10.0            # seconds to measure mirroring
POST_SPEECH_GAZE_WINDOW = 3.0  # seconds after speaking to track gaze target
INSIGHT_WINDOW = 60.0           # seconds of history for generating insights

# Score decay — scores drift toward neutral over time without new signals
SCORE_DECAY_RATE = 0.02  # per update toward neutral (50)
# Decay rates: points per second toward neutral when no new signals
DECAY_DISCOMFORT_PER_SEC = 0.4   # 2 points per 5 seconds
DECAY_SKEPTICISM_PER_SEC = 0.4   # 2 points per 5 seconds
DECAY_AGREEMENT_PER_SEC = 0.4    # toward 50 (neutral), 2 points per 5 seconds
DECAY_STRESS_PER_SEC = 0.333     # 1 point per 3 seconds

# Head pose thresholds (degrees)
NOD_PITCH_AMPLITUDE = 6.0    # min pitch change for a nod cycle (reduced false nod detection)
SHAKE_YAW_AMPLITUDE = 7.0    # min yaw change for a shake cycle
GAZE_AVERSION_YAW = 15.0     # yaw change threshold for gaze aversion
NOD_SHAKE_FREQ_MIN = 1.0     # Hz — minimum frequency for nod/shake (filter slow natural movements)
NOD_SHAKE_FREQ_MAX = 4.0     # Hz — maximum frequency

# Landmark measurement thresholds
LIP_COMPRESSION_RATIO = 0.60   # ratio below baseline to flag compression (40% drop)
BROW_LOWER_RATIO = 0.70        # ratio below baseline for furrowed brows
ASYMMETRY_THRESHOLD = 0.20     # normalized mouth corner height difference (reduce false positives)
CHIN_RETREAT_THRESHOLD = 0.85  # ratio of chin-to-nose distance vs baseline

# Freeze detection — variance threshold across all landmarks
FREEZE_VARIANCE_THRESHOLD = 0.3  # pixels — very low movement (more sensitive freeze detection)

# Cooldown periods (seconds) — prevent rapid-fire signal detection
COOLDOWN_LIP_COMPRESSION = 3.0
COOLDOWN_JAW_TENSION = 3.0
COOLDOWN_BROW_LOWERING = 3.0
COOLDOWN_ASYMMETRIC_EXPRESSION = 3.0
COOLDOWN_CHIN_RETREAT = 5.0

# Noise filter: require N signals of same type in window before scoring
NOISE_FILTER_MIN_COUNT = 2
NOISE_FILTER_WINDOW = 30.0  # seconds

# ── New Detection Thresholds ──────────────────────────────────────────

# Duchenne smile
DUCHENNE_EYE_CRINKLE_RATIO = 0.90   # EAR must drop to this fraction of baseline
SMILE_CORNER_ELEVATION = 3.0         # pixels mouth corners must rise above average

# Blink rate
BLINK_EAR_THRESHOLD = 0.21           # EAR below this = blink
BLINK_RATE_BASELINE_SAMPLES = 180    # ~60s at 3fps
BLINK_RATE_ELEVATED_RATIO = 1.4      # 40% above baseline = elevated
BLINK_RATE_SUPPRESSED_RATIO = 0.6    # 40% below baseline = suppressed

# Duping delight
DUPING_DELIGHT_SMILE_MIN = 0.3       # seconds — minimum smile duration
DUPING_DELIGHT_SMILE_MAX = 0.8       # seconds — maximum before suppression
DUPING_DELIGHT_COMPRESSION_WINDOW = 1.0  # seconds after smile for lip compression

# Head tilt
HEAD_TILT_THRESHOLD = 8.0            # degrees of roll for submission/interest
HEAD_TILT_RAPID_CHANGE = 12.0        # degrees change in <1s = uncertainty

# Chin raise
CHIN_RAISE_PITCH_THRESHOLD = -10.0   # pitch below this = chin up (looking down)
CHIN_RAISE_CHALLENGE_PITCH = -5.0    # milder chin raise + narrowed eyes = challenge
EYE_NARROW_RATIO = 0.80              # EAR below this fraction of baseline = narrowed

# Emotional contagion
CONTAGION_WINDOW = 5.0               # seconds to detect emotion spreading
CONTAGION_COOLDOWN = 10.0            # seconds between contagion events

# Emotion suppression
EMOTION_SUPPRESSION_DURATION = (0.1, 0.3)  # seconds — brief emotion flash
EMOTION_SUPPRESSION_COOLDOWN = 3.0

# Eye widening (pupil dilation proxy)
EYE_WIDENING_RATIO = 1.20            # EAR above 120% of baseline = widened

# Gaze break
MUTUAL_GAZE_MIN_DURATION = 1.0       # seconds of mutual gaze before break matters


def _dist(a, b) -> float:
    """Euclidean distance between two 2D points."""
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _angle_between(cx, cy, tx, ty) -> float:
    """Angle in degrees from (cx,cy) looking toward (tx,ty). 0=right, 90=up."""
    return math.degrees(math.atan2(cy - ty, tx - cx))


# ── Per-Person State ─────────────────────────────────────────────────────

class BehavioralState:
    """Accumulated behavioral state for a single person."""

    def __init__(self):
        # Raw landmark history for variance/micro-expression detection
        # Each entry: (timestamp, flattened_landmarks_array)
        self.landmark_history = deque(maxlen=300)  # ~100s at 3fps

        # Baselines (computed from first BASELINE_SAMPLES frames)
        self.baseline_lip_distance = None       # type: Optional[float]
        self.baseline_brow_height_left = None   # type: Optional[float]
        self.baseline_brow_height_right = None  # type: Optional[float]
        self.baseline_jaw_width = None          # type: Optional[float]
        self.baseline_face_area = None          # type: Optional[float]
        self.baseline_chin_nose_dist = None     # type: Optional[float]
        self.baseline_samples = 0
        # Accumulators for computing baseline averages
        self._baseline_lip_acc = 0.0
        self._baseline_brow_left_acc = 0.0
        self._baseline_brow_right_acc = 0.0
        self._baseline_jaw_acc = 0.0
        self._baseline_face_area_acc = 0.0
        self._baseline_chin_nose_acc = 0.0

        # Signal event deques: (timestamp, magnitude_or_detail)
        self.lip_compression_events = deque(maxlen=100)     # type: deque
        self.jaw_tension_events = deque(maxlen=100)         # type: deque
        self.gaze_aversion_events = deque(maxlen=100)       # type: deque
        self.freeze_events = deque(maxlen=50)               # type: deque
        self.nod_events = deque(maxlen=100)                 # type: deque
        self.head_shake_events = deque(maxlen=100)          # type: deque
        self.eyebrow_flash_events = deque(maxlen=100)       # type: deque
        self.micro_expression_events = deque(maxlen=50)     # type: deque
        self.asymmetric_expression_events = deque(maxlen=100)  # type: deque
        self.brow_lower_events = deque(maxlen=100)          # type: deque
        self.chin_retreat_events = deque(maxlen=100)        # type: deque
        self.lean_forward_events = deque(maxlen=100)        # type: deque

        # Rolling scores (0-100, 50 = neutral)
        self.discomfort_score = 0.0
        self.agreement_score = 50.0
        self.confidence_score = 50.0
        self.stress_score = 0.0
        self.skepticism_score = 0.0

        # Head pose history: (timestamp, pitch, yaw, roll)
        self.head_pose_history = deque(maxlen=300)  # type: deque

        # Face area history: (timestamp, area)
        self.face_area_history = deque(maxlen=300)  # type: deque

        # Speaking state tracking
        self.is_speaking = False
        self.last_speaking_ended = 0.0
        self.speaking_started = 0.0
        self.total_speaking_time = 0.0
        self.post_speech_gaze_targets = deque(maxlen=50)  # type: deque

        # Brow height history for eyebrow flash detection: (timestamp, avg_brow_height)
        self.brow_height_history = deque(maxlen=90)  # type: deque

        # For freeze detection: (timestamp, landmark_variance)
        self.movement_variance_history = deque(maxlen=90)  # type: deque

        # Mouth landmark history for micro-expression: (timestamp, left_corner_y, right_corner_y)
        self.mouth_corner_history = deque(maxlen=90)  # type: deque

        # Last known bbox center for gaze direction estimation
        self.last_bbox_center = (0.0, 0.0)  # type: Tuple[float, float]

        # Detection confidence history for self-touch proxy
        self.det_score_history = deque(maxlen=90)  # type: deque

        # ── New detection state ──

        # Duchenne smile detection
        self.duchenne_smile_events = deque(maxlen=100)   # type: deque
        self.social_smile_events = deque(maxlen=100)     # type: deque

        # Blink rate analysis
        self.blink_events = deque(maxlen=300)            # type: deque
        self.blink_rate_events = deque(maxlen=100)       # type: deque
        self._blink_state_closed = False
        self._blink_ear_baseline_acc = 0.0
        self._blink_ear_baseline_samples = 0
        self.baseline_ear = None       # type: Optional[float]
        self.baseline_blink_rate = None  # type: Optional[float]  # blinks/min from first 60s
        self._ear_history = deque(maxlen=300)  # (timestamp, ear)

        # Duping delight detection
        self.duping_delight_events = deque(maxlen=50)    # type: deque
        self._smile_trajectory = deque(maxlen=90)  # (timestamp, avg_corner_elevation)

        # Head tilt analysis
        self.head_tilt_events = deque(maxlen=100)        # type: deque

        # Chin raise/lower
        self.chin_raise_events = deque(maxlen=100)       # type: deque

        # Emotion suppression
        self.emotion_suppression_events = deque(maxlen=50)  # type: deque
        self._landmark_deviation_history = deque(maxlen=90)  # (timestamp, deviation_magnitude)

        # Eye widening (pupil dilation proxy)
        self.eye_widening_events = deque(maxlen=100)     # type: deque

        # New rolling scores
        self.deception_risk_score = 0.0
        self.emotional_influence_score = 0.0

        # Timestamp of last update and last signal (for decay)
        self.last_update = 0.0
        self._last_signal_time = 0.0  # timestamp of most recent signal detection


# ── Main Engine ──────────────────────────────────────────────────────────

class BehavioralEngine:
    """Deep behavioral psychology analysis from facial landmarks."""

    def __init__(self):
        # Per-person state tracking
        self._person_state = {}  # type: Dict[int, BehavioralState]
        # Person names for insight generation
        self._person_names = {}  # type: Dict[int, str]

        # Interpersonal tracking
        # (observer_pid, target_pid) -> deque of (timestamp, confidence)
        self._gaze_matrix = {}  # type: Dict[Tuple[int, int], deque]
        # (pid_a, pid_b) -> float mirror score
        self._mirror_scores = {}  # type: Dict[Tuple[int, int], float]

        # Global event log for insights
        self._insight_events = deque(maxlen=500)  # type: deque

        # Emotional contagion tracking (class-level)
        self._contagion_events = deque(maxlen=200)  # type: deque
        # Per-person emotion state snapshots: pid -> (timestamp, emotion_label)
        self._last_emotion_state = {}  # type: Dict[int, Tuple[float, str]]
        # Per-person contagion susceptibility: pid -> list of latencies
        self._contagion_susceptibility = {}  # type: Dict[int, list]
        # Per-person influence: pid -> count of times their emotion spread
        self._contagion_influence = {}  # type: Dict[int, int]

        # Gaze break tracking
        self._gaze_break_events = deque(maxlen=200)  # type: deque
        # Mutual gaze start times: (pid_a, pid_b) -> start_timestamp
        self._mutual_gaze_starts = {}  # type: Dict[Tuple[int, int], float]

        # Session start time
        self._session_start = time.time()

    def _get_state(self, person_id: int) -> BehavioralState:
        if person_id not in self._person_state:
            self._person_state[person_id] = BehavioralState()
        return self._person_state[person_id]

    def _pid_from_state(self, state: BehavioralState) -> Optional[int]:
        """Reverse-lookup person_id from state object."""
        for pid, s in self._person_state.items():
            if s is state:
                return pid
        return None

    # ── Main Update (called per-frame per-person) ────────────────────

    def update(
        self,
        person_id: int,
        name: str,
        landmarks_106: Optional[list],
        head_pose: Optional[list],
        bbox: Optional[list],
        face_det_score: float,
        is_speaking: bool,
        timestamp: float,
        all_face_positions: Optional[Dict[int, Tuple[float, float]]] = None,
    ):
        """
        Ingest per-frame data for one person. Called from main processing loop.

        Args:
            person_id: stable person identifier
            name: display name
            landmarks_106: list of [x,y] or [x,y,z] points (None or 5/68/106 points)
            head_pose: [pitch, yaw, roll] in degrees, or None
            bbox: [x1, y1, x2, y2] bounding box
            face_det_score: detection confidence 0-1
            is_speaking: whether this person is currently speaking
            timestamp: epoch time
            all_face_positions: {pid: (center_x, center_y)} for all faces in frame
        """
        state = self._get_state(person_id)
        self._person_names[person_id] = name
        state.last_update = timestamp

        # Store detection confidence for self-touch proxy
        state.det_score_history.append((timestamp, face_det_score))

        # Store bbox center and face area
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            state.last_bbox_center = (cx, cy)
            area = (x2 - x1) * (y2 - y1)
            state.face_area_history.append((timestamp, area))

        # Store head pose
        if head_pose is not None:
            pitch, yaw, roll = head_pose[0], head_pose[1], head_pose[2]
            state.head_pose_history.append((timestamp, pitch, yaw, roll))

        # Track speaking state transitions
        if is_speaking and not state.is_speaking:
            state.speaking_started = timestamp
        elif not is_speaking and state.is_speaking:
            state.last_speaking_ended = timestamp
            state.total_speaking_time += timestamp - state.speaking_started
        state.is_speaking = is_speaking

        # Only do deep landmark analysis with 106 points
        lm_count = len(landmarks_106) if landmarks_106 is not None else 0
        if lm_count == 106:
            pts = landmarks_106
            # Use only x, y (drop z if present)
            flat = np.array([[p[0], p[1]] for p in pts], dtype=np.float32)

            # Store landmark snapshot for variance/micro-expression
            state.landmark_history.append((timestamp, flat))

            # Extract measurements
            self._update_measurements(state, pts, flat, timestamp)

            # Update baselines
            self._update_baseline(state, pts, flat)

            # Compute and store EAR for blink/eye-based detections
            ear = self._compute_ear(pts)
            state._ear_history.append((timestamp, ear))
            self._update_ear_baseline(state, ear)

            # Detect signals — fast baseline enables basic detections sooner
            if state.baseline_samples >= FAST_BASELINE_SAMPLES:
                self._detect_discomfort(state, pts, timestamp)
                self._detect_agreement(state, pts, timestamp)
                self._detect_skepticism(state, pts, timestamp)
                self._detect_stress(state, pts, flat, timestamp)
            # Advanced detections require full baseline
            if state.baseline_samples >= BASELINE_SAMPLES:
                self._detect_duchenne_smile(state, pts, ear, timestamp)
                self._detect_blink_rate(state, ear, timestamp)
                self._detect_duping_delight(state, pts, timestamp)
                self._detect_emotion_suppression(state, flat, timestamp)
                self._detect_eye_widening(state, ear, timestamp)

        # Detect head-pose-based signals even without 106 landmarks
        if head_pose is not None:
            self._detect_nod_shake(state, timestamp)
            self._detect_gaze_aversion(state, timestamp)
            self._detect_freeze_from_pose(state, timestamp)
            self._detect_head_tilt(state, timestamp)
            self._detect_chin_raise(state, timestamp)

        # Proximity / lean forward detection from bbox
        if bbox is not None and state.baseline_face_area is not None:
            self._detect_lean_forward(state, timestamp)

        # Gaze direction → interpersonal matrix
        if head_pose is not None and all_face_positions:
            self._update_gaze_matrix(person_id, state, head_pose, all_face_positions, timestamp)

        # Post-speech gaze tracking
        if not is_speaking and state.last_speaking_ended > 0:
            elapsed = timestamp - state.last_speaking_ended
            if 0.3 < elapsed < POST_SPEECH_GAZE_WINDOW and head_pose is not None and all_face_positions:
                target = self._estimate_gaze_target(person_id, head_pose, state.last_bbox_center, all_face_positions)
                if target is not None:
                    state.post_speech_gaze_targets.append((timestamp, target))

        # Compute mirroring between pairs
        if all_face_positions and len(all_face_positions) >= 2:
            self._update_mirroring(person_id, timestamp)

        # Emotional contagion tracking (needs multiple people)
        if len(self._person_state) >= 2:
            self._update_emotional_contagion(person_id, state, timestamp)

        # Gaze break analysis (needs gaze matrix)
        if head_pose is not None and all_face_positions and len(all_face_positions) >= 2:
            self._detect_gaze_breaks(person_id, head_pose, all_face_positions, timestamp)

        # Recompute rolling scores
        self._recompute_scores(state, timestamp)

        # Self-touch proxy detection
        self._detect_self_touch_proxy(state, timestamp)

    # ── Measurement Extraction ───────────────────────────────────────

    def _update_measurements(self, state: BehavioralState, pts: list,
                             flat: np.ndarray, timestamp: float):
        """Extract and store key measurements from 106-point landmarks."""
        # Mouth corner heights for asymmetry tracking
        left_corner_y = pts[52][1]
        right_corner_y = pts[58][1]
        state.mouth_corner_history.append((timestamp, left_corner_y, right_corner_y))

        # Brow height (distance from brow center to eye top)
        # Left: brow ~47, eye top ~35
        left_brow_h = _dist(pts[47], pts[35])
        right_brow_h = _dist(pts[101], pts[89])
        avg_brow = (left_brow_h + right_brow_h) / 2.0
        state.brow_height_history.append((timestamp, avg_brow))

        # Movement variance (how much landmarks moved since last frame)
        if len(state.landmark_history) >= 2:
            prev_ts, prev_flat = state.landmark_history[-2]
            dt = timestamp - prev_ts
            if 0.01 < dt < 2.0:  # sanity check on frame interval
                diff = flat - prev_flat
                variance = float(np.mean(np.sum(diff ** 2, axis=1)))
                state.movement_variance_history.append((timestamp, variance))

    def _update_baseline(self, state: BehavioralState, pts: list, flat: np.ndarray):
        """Accumulate baseline measurements from first N frames."""
        if state.baseline_samples >= BASELINE_SAMPLES:
            return

        # Lip distance (vertical distance at mouth center)
        lip_dist = _dist(pts[57], pts[65])  # upper lip top center to lower lip bottom center
        state._baseline_lip_acc += lip_dist

        # Brow heights
        left_brow_h = _dist(pts[47], pts[35])
        right_brow_h = _dist(pts[101], pts[89])
        state._baseline_brow_left_acc += left_brow_h
        state._baseline_brow_right_acc += right_brow_h

        # Jaw width (distance between jaw points ~13 and ~19)
        jaw_width = _dist(pts[13], pts[19])
        state._baseline_jaw_acc += jaw_width

        # Face area from bbox (already stored in face_area_history)
        if state.face_area_history:
            state._baseline_face_area_acc += state.face_area_history[-1][1]

        # Chin-to-nose distance (chin ~16, nose tip ~72)
        chin_nose = _dist(pts[16], pts[72])
        state._baseline_chin_nose_acc += chin_nose

        state.baseline_samples += 1

        # Early baselines at FAST_BASELINE for basic detection
        if state.baseline_samples == FAST_BASELINE_SAMPLES:
            n = float(FAST_BASELINE_SAMPLES)
            state.baseline_lip_distance = state._baseline_lip_acc / n
            state.baseline_brow_height_left = state._baseline_brow_left_acc / n
            state.baseline_brow_height_right = state._baseline_brow_right_acc / n
            state.baseline_jaw_width = state._baseline_jaw_acc / n
            state.baseline_face_area = state._baseline_face_area_acc / n if state._baseline_face_area_acc > 0 else None
            state.baseline_chin_nose_dist = state._baseline_chin_nose_acc / n

        # Refine baselines when we have full samples
        if state.baseline_samples == BASELINE_SAMPLES:
            n = float(BASELINE_SAMPLES)
            state.baseline_lip_distance = state._baseline_lip_acc / n
            state.baseline_brow_height_left = state._baseline_brow_left_acc / n
            state.baseline_brow_height_right = state._baseline_brow_right_acc / n
            state.baseline_jaw_width = state._baseline_jaw_acc / n
            state.baseline_face_area = state._baseline_face_area_acc / n if state._baseline_face_area_acc > 0 else None
            state.baseline_chin_nose_dist = state._baseline_chin_nose_acc / n

    # ── Signal Detection: Discomfort ─────────────────────────────────

    def _detect_discomfort(self, state: BehavioralState, pts: list, timestamp: float):
        """Detect discomfort signals from landmarks."""
        # Lip compression: vertical lip distance drops significantly
        if state.baseline_lip_distance and state.baseline_lip_distance > 0:
            lip_dist = _dist(pts[57], pts[65])
            ratio = lip_dist / state.baseline_lip_distance
            if ratio < LIP_COMPRESSION_RATIO:
                if not state.lip_compression_events or timestamp - state.lip_compression_events[-1][0] > COOLDOWN_LIP_COMPRESSION:
                    state.lip_compression_events.append((timestamp, ratio))

        # Jaw tension: jaw width narrows relative to baseline
        if state.baseline_jaw_width and state.baseline_jaw_width > 0:
            jaw_width = _dist(pts[13], pts[19])
            ratio = jaw_width / state.baseline_jaw_width
            if ratio < 0.90:  # jaw narrowing > 10%
                if not state.jaw_tension_events or timestamp - state.jaw_tension_events[-1][0] > COOLDOWN_JAW_TENSION:
                    state.jaw_tension_events.append((timestamp, ratio))

    def _detect_gaze_aversion(self, state: BehavioralState, timestamp: float):
        """Detect sudden gaze aversion from head pose changes."""
        if len(state.head_pose_history) < 3:
            return

        # Look at yaw change over last ~0.5s
        recent = [(t, p, y, r) for t, p, y, r in state.head_pose_history
                  if timestamp - t < GAZE_AVERSION_THRESHOLD]
        if len(recent) < 2:
            return

        yaw_start = recent[0][2]
        yaw_end = recent[-1][2]
        dt = recent[-1][0] - recent[0][0]

        if dt > 0.05 and abs(yaw_end - yaw_start) > GAZE_AVERSION_YAW:
            # Sudden yaw shift — gaze aversion
            # Cooldown: don't fire more than once per 2 seconds
            if not state.gaze_aversion_events or timestamp - state.gaze_aversion_events[-1][0] > 2.0:
                state.gaze_aversion_events.append((timestamp, abs(yaw_end - yaw_start)))

    def _detect_freeze_from_pose(self, state: BehavioralState, timestamp: float):
        """Detect freeze response: near-zero movement for 2+ seconds."""
        if len(state.movement_variance_history) < 6:
            return

        # Check if variance has been very low for FREEZE_MIN_DURATION
        cutoff = timestamp - FREEZE_MIN_DURATION
        recent = [(t, v) for t, v in state.movement_variance_history if t >= cutoff]
        if len(recent) < 3:
            return

        avg_var = sum(v for _, v in recent) / len(recent)
        if avg_var < FREEZE_VARIANCE_THRESHOLD:
            # All facial movement near zero — freeze response
            if not state.freeze_events or timestamp - state.freeze_events[-1][0] > 5.0:
                state.freeze_events.append((timestamp, avg_var))
                self._log_insight(timestamp, [state], "freeze_response",
                                  "Freeze response detected — near-zero facial movement")

    # ── Signal Detection: Agreement / Engagement ─────────────────────

    def _detect_agreement(self, state: BehavioralState, pts: list, timestamp: float):
        """Detect agreement signals from landmarks."""
        # Eyebrow flash: brief spike in brow height
        self._detect_eyebrow_flash(state, timestamp)

    def _detect_eyebrow_flash(self, state: BehavioralState, timestamp: float):
        """Detect brief eyebrow raise (0.15-0.6s) indicating recognition/agreement."""
        if len(state.brow_height_history) < 6:
            return
        if state.baseline_brow_height_left is None:
            return

        baseline_avg = (state.baseline_brow_height_left + state.baseline_brow_height_right) / 2.0
        if baseline_avg <= 0:
            return

        # Look for a spike pattern: low → high → low within the flash window
        recent = [(t, h) for t, h in state.brow_height_history
                  if timestamp - t < 1.0]
        if len(recent) < 3:
            return

        heights = [h / baseline_avg for _, h in recent]
        peak = max(heights)
        peak_idx = heights.index(peak)

        # Flash = peak > 1.25x baseline, surrounded by normal values
        if peak > 1.25 and peak_idx > 0 and peak_idx < len(heights) - 1:
            before = heights[peak_idx - 1]
            after = heights[-1]
            if before < 1.15 and after < 1.15:
                # Check duration of elevated brow
                flash_start = None
                flash_end = None
                for t, h in recent:
                    ratio = h / baseline_avg
                    if ratio > 1.2 and flash_start is None:
                        flash_start = t
                    elif ratio < 1.15 and flash_start is not None:
                        flash_end = t
                        break

                if flash_start and flash_end:
                    duration = flash_end - flash_start
                    if EYEBROW_FLASH_DURATION[0] <= duration <= EYEBROW_FLASH_DURATION[1]:
                        if not state.eyebrow_flash_events or timestamp - state.eyebrow_flash_events[-1][0] > 1.5:
                            state.eyebrow_flash_events.append((timestamp, duration))

    def _detect_nod_shake(self, state: BehavioralState, timestamp: float):
        """Detect head nodding (pitch oscillation) and shaking (yaw oscillation)."""
        cutoff = timestamp - NOD_SHAKE_WINDOW
        recent = [(t, p, y, r) for t, p, y, r in state.head_pose_history if t >= cutoff]
        if len(recent) < 6:
            return

        pitches = [p for _, p, _, _ in recent]
        yaws = [y for _, _, y, _ in recent]
        times = [t for t, _, _, _ in recent]
        duration = times[-1] - times[0]
        if duration < 0.5:
            return

        # Count zero-crossings on detrended signal to estimate frequency
        nod_freq = self._estimate_oscillation_freq(pitches, times)
        shake_freq = self._estimate_oscillation_freq(yaws, times)

        # Amplitude
        pitch_range = max(pitches) - min(pitches)
        yaw_range = max(yaws) - min(yaws)

        # Nod: pitch oscillation at 0.8-4 Hz with sufficient amplitude
        if (NOD_SHAKE_FREQ_MIN <= nod_freq <= NOD_SHAKE_FREQ_MAX
                and pitch_range >= NOD_PITCH_AMPLITUDE
                and yaw_range < pitch_range * 1.5):  # pitch dominant
            if not state.nod_events or timestamp - state.nod_events[-1][0] > 1.0:
                state.nod_events.append((timestamp, nod_freq))

        # Shake: yaw oscillation at 0.8-4 Hz with sufficient amplitude
        if (NOD_SHAKE_FREQ_MIN <= shake_freq <= NOD_SHAKE_FREQ_MAX
                and yaw_range >= SHAKE_YAW_AMPLITUDE
                and pitch_range < yaw_range * 1.5):  # yaw dominant
            if not state.head_shake_events or timestamp - state.head_shake_events[-1][0] > 1.0:
                state.head_shake_events.append((timestamp, shake_freq))

    @staticmethod
    def _estimate_oscillation_freq(values: list, times: list) -> float:
        """Estimate oscillation frequency via zero-crossing rate on detrended signal."""
        if len(values) < 4:
            return 0.0
        # Detrend: subtract linear fit
        mean_val = sum(values) / len(values)
        detrended = [v - mean_val for v in values]

        # Count zero crossings
        crossings = 0
        for i in range(1, len(detrended)):
            if detrended[i - 1] * detrended[i] < 0:
                crossings += 1

        duration = times[-1] - times[0]
        if duration <= 0:
            return 0.0

        # Each full cycle has 2 zero crossings
        freq = (crossings / 2.0) / duration
        return freq

    def _detect_lean_forward(self, state: BehavioralState, timestamp: float):
        """Detect leaning forward via face area increase over 5s."""
        if state.baseline_face_area is None or state.baseline_face_area <= 0:
            return
        if len(state.face_area_history) < 5:
            return

        # Rate of change over last 5 seconds
        cutoff = timestamp - 5.0
        recent = [(t, a) for t, a in state.face_area_history if t >= cutoff]
        if len(recent) < 3:
            return

        current = recent[-1][1]
        earliest = recent[0][1]
        dt = recent[-1][0] - recent[0][0]
        if dt < 1.0:
            return

        # Ratio relative to baseline
        current_ratio = current / state.baseline_face_area
        rate = (current - earliest) / (earliest + 1e-6) / dt  # fractional change per second

        if current_ratio > 1.10 and rate > 0.01:
            if not state.lean_forward_events or timestamp - state.lean_forward_events[-1][0] > 3.0:
                state.lean_forward_events.append((timestamp, current_ratio))

    # ── Signal Detection: Skepticism / Disagreement ──────────────────

    def _detect_skepticism(self, state: BehavioralState, pts: list, timestamp: float):
        """Detect skepticism signals from landmarks."""
        # Asymmetric mouth expression
        left_y = pts[52][1]
        right_y = pts[58][1]
        mouth_width = _dist(pts[52], pts[58])
        if mouth_width > 1:
            asym = abs(left_y - right_y) / mouth_width
            if asym > ASYMMETRY_THRESHOLD:
                if not state.asymmetric_expression_events or timestamp - state.asymmetric_expression_events[-1][0] > COOLDOWN_ASYMMETRIC_EXPRESSION:
                    state.asymmetric_expression_events.append((timestamp, asym))

        # Brow lowering (furrowed brows)
        if state.baseline_brow_height_left and state.baseline_brow_height_left > 0:
            left_brow_h = _dist(pts[47], pts[35])
            right_brow_h = _dist(pts[101], pts[89])
            baseline_avg = (state.baseline_brow_height_left + state.baseline_brow_height_right) / 2.0
            current_avg = (left_brow_h + right_brow_h) / 2.0
            if baseline_avg > 0 and current_avg / baseline_avg < BROW_LOWER_RATIO:
                if not state.brow_lower_events or timestamp - state.brow_lower_events[-1][0] > COOLDOWN_BROW_LOWERING:
                    state.brow_lower_events.append((timestamp, current_avg / baseline_avg))

        # Chin retreat
        if state.baseline_chin_nose_dist and state.baseline_chin_nose_dist > 0:
            chin_nose = _dist(pts[16], pts[72])
            ratio = chin_nose / state.baseline_chin_nose_dist
            if ratio < CHIN_RETREAT_THRESHOLD:
                if not state.chin_retreat_events or timestamp - state.chin_retreat_events[-1][0] > COOLDOWN_CHIN_RETREAT:
                    state.chin_retreat_events.append((timestamp, ratio))

    # ── Signal Detection: Stress / Cognitive Load ────────────────────

    def _detect_stress(self, state: BehavioralState, pts: list,
                       flat: np.ndarray, timestamp: float):
        """Detect stress indicators from landmarks."""
        # Micro-expressions: brief deviations from sustained expression
        self._detect_micro_expressions(state, timestamp)

    def _detect_micro_expressions(self, state: BehavioralState, timestamp: float):
        """Detect very brief (<0.5s) expression changes that deviate from sustained expression."""
        if len(state.mouth_corner_history) < 10:
            return

        # Look at mouth corner trajectory over last 2 seconds
        cutoff = timestamp - 2.0
        recent = [(t, ly, ry) for t, ly, ry in state.mouth_corner_history if t >= cutoff]
        if len(recent) < 6:
            return

        # Compute rolling average mouth corner positions
        avg_left = sum(ly for _, ly, _ in recent) / len(recent)
        avg_right = sum(ry for _, _, ry in recent) / len(recent)

        # Look for brief deviations in last 0.5s
        micro_cutoff = timestamp - MICRO_EXPRESSION_WINDOW
        micro_recent = [(t, ly, ry) for t, ly, ry in recent if t >= micro_cutoff]
        if not micro_recent:
            return

        for t, ly, ry in micro_recent:
            # Brief downturn (negative emotion leak during neutral/positive expression)
            left_dev = ly - avg_left
            right_dev = ry - avg_right
            # Both corners moving down = brief sadness/displeasure
            # Using face-relative threshold: deviation > 3 pixels in a normalized face
            if left_dev > 3.0 and right_dev > 3.0:
                if not state.micro_expression_events or timestamp - state.micro_expression_events[-1][0] > 2.0:
                    state.micro_expression_events.append((timestamp, "brief_downturn"))
                    break
            # One corner up, other down = contempt flash
            elif abs(left_dev - right_dev) > 5.0:
                if not state.micro_expression_events or timestamp - state.micro_expression_events[-1][0] > 2.0:
                    state.micro_expression_events.append((timestamp, "contempt_flash"))
                    break

    def _detect_self_touch_proxy(self, state: BehavioralState, timestamp: float):
        """
        Self-touch proxy: rapid small head movements + momentary detection confidence drop.
        If face det score drops briefly while person is still tracked, they may be
        touching their face.
        """
        if len(state.det_score_history) < 5:
            return

        cutoff = timestamp - 3.0
        recent = [(t, s) for t, s in state.det_score_history if t >= cutoff]
        if len(recent) < 3:
            return

        scores = [s for _, s in recent]
        avg_score = sum(scores) / len(scores)
        min_score = min(scores)

        # Brief confidence dip while still detected = partial occlusion
        if avg_score > 0.7 and min_score < 0.5:
            # Check for head movement in same window
            head_recent = [(t, p, y, r) for t, p, y, r in state.head_pose_history
                           if t >= cutoff]
            if len(head_recent) >= 3:
                yaws = [abs(y) for _, _, y, _ in head_recent]
                yaw_var = max(yaws) - min(yaws)
                if yaw_var > 8:  # some head movement
                    # This is a weak signal — just adds to stress accumulator
                    state.stress_score = min(100.0, state.stress_score + 2.0)

    # ── Interpersonal Dynamics ───────────────────────────────────────

    def _estimate_gaze_target(
        self,
        observer_pid: int,
        head_pose: list,
        observer_center: Tuple[float, float],
        all_face_positions: Dict[int, Tuple[float, float]],
    ) -> Optional[int]:
        """
        Estimate who the observer is looking at based on yaw angle and
        positions of other faces in the frame.
        Returns target person_id or None.
        """
        if len(all_face_positions) < 2:
            return None

        _, yaw, _ = head_pose[0], head_pose[1], head_pose[2]
        ox, oy = observer_center

        # Convert yaw to approximate gaze direction vector in image space
        # Positive yaw = looking right (in camera view), negative = left
        gaze_dx = math.sin(math.radians(yaw))
        gaze_dy = 0  # simplification: horizontal gaze only

        best_target = None
        best_score = -1.0

        for pid, (tx, ty) in all_face_positions.items():
            if pid == observer_pid:
                continue

            # Vector from observer to target
            dx = tx - ox
            dy = ty - oy
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 1.0:
                continue

            # Normalize
            ndx = dx / dist
            # Dot product with gaze direction (higher = more aligned)
            alignment = gaze_dx * ndx  # simplified to horizontal

            # Also consider: target should be roughly in front
            # If yaw is small (< 10°), they could be looking at anyone roughly centered
            yaw_tolerance = max(0.3, 1.0 - abs(yaw) / 45.0)

            score = alignment + yaw_tolerance * (1.0 / (1.0 + dist / 200.0))

            if score > best_score and score > 0.1:
                best_score = score
                best_target = pid

        return best_target

    def _update_gaze_matrix(
        self,
        observer_pid: int,
        state: BehavioralState,
        head_pose: list,
        all_face_positions: Dict[int, Tuple[float, float]],
        timestamp: float,
    ):
        """Update who-looks-at-whom matrix."""
        target = self._estimate_gaze_target(
            observer_pid, head_pose, state.last_bbox_center, all_face_positions
        )
        if target is None:
            return

        key = (observer_pid, target)
        if key not in self._gaze_matrix:
            self._gaze_matrix[key] = deque(maxlen=600)  # ~10 min at 1/sec
        self._gaze_matrix[key].append((timestamp, 1.0))

    def _update_mirroring(self, person_id: int, timestamp: float):
        """
        Compute head pose synchronization (mirroring) between this person
        and all others. Mirroring = similar pitch/yaw trajectories within 1-2s lag.
        """
        state_a = self._person_state.get(person_id)
        if state_a is None or len(state_a.head_pose_history) < 10:
            return

        cutoff = timestamp - MIRROR_WINDOW
        poses_a = [(t, p, y) for t, p, y, _ in state_a.head_pose_history if t >= cutoff]
        if len(poses_a) < 5:
            return

        for other_pid, state_b in self._person_state.items():
            if other_pid == person_id:
                continue
            if len(state_b.head_pose_history) < 10:
                continue

            poses_b = [(t, p, y) for t, p, y, _ in state_b.head_pose_history if t >= cutoff]
            if len(poses_b) < 5:
                continue

            # Simple cross-correlation proxy: compare direction of change
            # For each frame in A, find closest-in-time frame in B (with 0-2s lag)
            sync_count = 0
            total_count = 0

            for i in range(1, len(poses_a)):
                ta = poses_a[i][0]
                dp_a = poses_a[i][1] - poses_a[i - 1][1]  # pitch change
                dy_a = poses_a[i][2] - poses_a[i - 1][2]  # yaw change

                # Find matching frame in B (same time or 0.5-2s later)
                for j in range(1, len(poses_b)):
                    tb = poses_b[j][0]
                    lag = tb - ta
                    if lag < -0.5:
                        continue
                    if lag > 2.5:
                        break

                    dp_b = poses_b[j][1] - poses_b[j - 1][1]
                    dy_b = poses_b[j][2] - poses_b[j - 1][2]

                    # Same direction of movement = mirroring
                    pitch_sync = (dp_a * dp_b > 0) if abs(dp_a) > 1.0 and abs(dp_b) > 1.0 else False
                    yaw_sync = (dy_a * dy_b > 0) if abs(dy_a) > 1.0 and abs(dy_b) > 1.0 else False

                    if pitch_sync or yaw_sync:
                        sync_count += 1
                    total_count += 1
                    break  # only match once per A frame

            if total_count > 0:
                pair_key = (min(person_id, other_pid), max(person_id, other_pid))
                mirror_score = sync_count / total_count
                # Exponential moving average
                prev = self._mirror_scores.get(pair_key, 0.5)
                self._mirror_scores[pair_key] = prev * 0.8 + mirror_score * 0.2

    # ── Advanced Detection Methods ───────────────────────────────────

    @staticmethod
    def _compute_ear(pts: list) -> float:
        """
        Compute Eye Aspect Ratio (EAR) averaged over both eyes.

        Left eye: pts 35(upper), 36, 37, 39(inner), 40(lower), 41
        Right eye: pts 89(upper), 90, 91, 93(inner), 94(lower), 95

        EAR = (|p1-p5| + |p2-p4|) / (2 * |p0-p3|) per eye.
        """
        # Left eye EAR
        l_v1 = _dist(pts[36], pts[41])
        l_v2 = _dist(pts[37], pts[40])
        l_h = _dist(pts[33], pts[39])
        left_ear = (l_v1 + l_v2) / (2.0 * l_h) if l_h > 0 else 0.3

        # Right eye EAR
        r_v1 = _dist(pts[90], pts[95])
        r_v2 = _dist(pts[91], pts[94])
        r_h = _dist(pts[87], pts[93])
        right_ear = (r_v1 + r_v2) / (2.0 * r_h) if r_h > 0 else 0.3

        return (left_ear + right_ear) / 2.0

    def _update_ear_baseline(self, state: BehavioralState, ear: float):
        """Accumulate EAR baseline from first 60s of samples."""
        if state._blink_ear_baseline_samples >= BLINK_RATE_BASELINE_SAMPLES:
            return
        # Only accumulate non-blink frames (EAR above threshold)
        if ear > BLINK_EAR_THRESHOLD:
            state._blink_ear_baseline_acc += ear
            state._blink_ear_baseline_samples += 1
            if state._blink_ear_baseline_samples == BLINK_RATE_BASELINE_SAMPLES:
                state.baseline_ear = state._blink_ear_baseline_acc / BLINK_RATE_BASELINE_SAMPLES

    def _detect_duchenne_smile(self, state: BehavioralState, pts: list,
                               ear: float, timestamp: float):
        """
        Detect genuine (Duchenne) vs social smile.

        Duchenne: mouth corners elevated AND eye area decreases (eye crinkle).
        Social: mouth corners elevated WITHOUT eye crinkle.
        """
        if state.baseline_ear is None:
            return

        # Check mouth corner elevation (pts 52, 58 are mouth corners)
        # In image coords, UP = smaller y. Compare to recent average.
        if len(state.mouth_corner_history) < 10:
            return

        cutoff = timestamp - 2.0
        recent_mouth = [(t, ly, ry) for t, ly, ry in state.mouth_corner_history if t >= cutoff]
        if len(recent_mouth) < 5:
            return

        avg_left = sum(ly for _, ly, _ in recent_mouth) / len(recent_mouth)
        avg_right = sum(ry for _, _, ry in recent_mouth) / len(recent_mouth)

        current_left = pts[52][1]
        current_right = pts[58][1]

        # Both corners elevated (y decreased — in image coords, up is smaller)
        left_elevated = avg_left - current_left > SMILE_CORNER_ELEVATION
        right_elevated = avg_right - current_right > SMILE_CORNER_ELEVATION

        if not (left_elevated and right_elevated):
            return

        # Check eye crinkle: EAR drops below baseline ratio
        ear_ratio = ear / state.baseline_ear if state.baseline_ear > 0 else 1.0

        if ear_ratio < DUCHENNE_EYE_CRINKLE_RATIO:
            # Genuine Duchenne smile — eye crinkle present
            if not state.duchenne_smile_events or timestamp - state.duchenne_smile_events[-1][0] > 2.0:
                state.duchenne_smile_events.append((timestamp, ear_ratio))
        else:
            # Social smile — no eye crinkle
            if not state.social_smile_events or timestamp - state.social_smile_events[-1][0] > 2.0:
                state.social_smile_events.append((timestamp, ear_ratio))

    def _detect_blink_rate(self, state: BehavioralState, ear: float, timestamp: float):
        """
        Track blink events and compute blinks-per-minute.

        Blink = EAR drops below 0.21 then recovers.
        Elevated rate while speaking = cognitive load/stress.
        Suppressed rate = hyperfocus or deception.
        """
        # Detect blink transitions
        if ear < BLINK_EAR_THRESHOLD:
            if not state._blink_state_closed:
                state._blink_state_closed = True
        else:
            if state._blink_state_closed:
                # Blink completed (was closed, now open)
                state._blink_state_closed = False
                state.blink_events.append((timestamp, ear))

        # Compute blinks per minute in rolling 30s window
        window_cutoff = timestamp - 30.0
        recent_blinks = [t for t, _ in state.blink_events if t >= window_cutoff]
        blinks_in_window = len(recent_blinks)
        bpm = blinks_in_window * 2.0  # 30s window → multiply by 2 for per-minute

        # Establish baseline blink rate from first 60s of blink data
        if state.baseline_blink_rate is None and len(state.blink_events) >= 3:
            first_blink_time = state.blink_events[0][0]
            elapsed = timestamp - first_blink_time
            if elapsed >= 60.0:
                baseline_cutoff = first_blink_time + 60.0
                baseline_blinks = sum(1 for t, _ in state.blink_events if t <= baseline_cutoff)
                state.baseline_blink_rate = baseline_blinks / (elapsed / 60.0) if elapsed > 0 else 15.0

        if state.baseline_blink_rate is None or state.baseline_blink_rate <= 0:
            return

        ratio = bpm / state.baseline_blink_rate
        # Only log significant deviations with cooldown
        if not state.blink_rate_events or timestamp - state.blink_rate_events[-1][0] > 5.0:
            if ratio > BLINK_RATE_ELEVATED_RATIO:
                detail = "elevated"
                if state.is_speaking:
                    detail = "elevated_while_speaking"
                state.blink_rate_events.append((timestamp, {"bpm": round(bpm, 1),
                                                            "ratio": round(ratio, 2),
                                                            "interpretation": detail}))
            elif ratio < BLINK_RATE_SUPPRESSED_RATIO and bpm > 0:
                state.blink_rate_events.append((timestamp, {"bpm": round(bpm, 1),
                                                            "ratio": round(ratio, 2),
                                                            "interpretation": "suppressed"}))

    def _detect_duping_delight(self, state: BehavioralState, pts: list, timestamp: float):
        """
        Detect duping delight: brief smile quickly suppressed, followed by lip compression.

        Pattern: mouth corners rise → quickly return to neutral (0.3-0.8s) → lip compression within 1s.
        """
        if len(state.mouth_corner_history) < 10:
            return

        # Track smile trajectory (average corner elevation relative to recent baseline)
        cutoff = timestamp - 3.0
        recent = [(t, ly, ry) for t, ly, ry in state.mouth_corner_history if t >= cutoff]
        if len(recent) < 6:
            return

        # Use first half as local baseline
        half = len(recent) // 2
        baseline_left = sum(ly for _, ly, _ in recent[:half]) / half
        baseline_right = sum(ry for _, _, ry in recent[:half]) / half

        # Current elevation (negative = up in image coords)
        current_left = pts[52][1] - baseline_left
        current_right = pts[58][1] - baseline_right

        avg_elevation = (current_left + current_right) / 2.0
        state._smile_trajectory.append((timestamp, avg_elevation))

        if len(state._smile_trajectory) < 10:
            return

        # Look for pattern: smile peak followed by suppression
        traj = [(t, e) for t, e in state._smile_trajectory if timestamp - t < 2.0]
        if len(traj) < 6:
            return

        # Find smile peak (most negative = highest smile in image coords)
        elevations = [e for _, e in traj]
        min_elev = min(elevations)
        min_idx = elevations.index(min_elev)

        if min_elev > -SMILE_CORNER_ELEVATION:
            return  # No smile detected

        peak_time = traj[min_idx][0]
        # Check if smile was suppressed (returned to near-zero)
        suppressed = False
        suppression_time = None
        for t, e in traj[min_idx + 1:]:
            dt = t - peak_time
            if DUPING_DELIGHT_SMILE_MIN <= dt <= DUPING_DELIGHT_SMILE_MAX and abs(e) < SMILE_CORNER_ELEVATION * 0.5:
                suppressed = True
                suppression_time = t
                break

        if not suppressed or suppression_time is None:
            return

        # Check for lip compression following the suppression
        for t, _ in state.lip_compression_events:
            if 0 < t - suppression_time < DUPING_DELIGHT_COMPRESSION_WINDOW:
                if not state.duping_delight_events or timestamp - state.duping_delight_events[-1][0] > 5.0:
                    state.duping_delight_events.append((timestamp, {
                        "smile_duration": round(suppression_time - peak_time, 2),
                        "compression_latency": round(t - suppression_time, 2),
                    }))
                return

    def _detect_head_tilt(self, state: BehavioralState, timestamp: float):
        """
        Analyze head tilt (roll) for submission/interest/challenge signals.

        Sustained tilt > 8° = submission/interest.
        Combined with chin raise (pitch < -5°) = challenging posture.
        Rapid tilt changes = uncertainty.
        """
        if len(state.head_pose_history) < 5:
            return

        latest = state.head_pose_history[-1]
        _, pitch, yaw, roll = latest

        # Cooldown
        if state.head_tilt_events and timestamp - state.head_tilt_events[-1][0] < 3.0:
            return

        abs_roll = abs(roll)
        direction = "left" if roll > 0 else "right"

        if abs_roll > HEAD_TILT_THRESHOLD:
            # Check if sustained (last 1s of data)
            cutoff = timestamp - 1.0
            recent_rolls = [r for t, p, y, r in state.head_pose_history if t >= cutoff]
            if len(recent_rolls) >= 2 and all(abs(r) > HEAD_TILT_THRESHOLD * 0.8 for r in recent_rolls):
                if pitch < CHIN_RAISE_CHALLENGE_PITCH:
                    interpretation = "challenging_posture"
                else:
                    interpretation = "submission_interest"
                state.head_tilt_events.append((timestamp, {
                    "roll": round(roll, 1),
                    "direction": direction,
                    "interpretation": interpretation,
                }))
                return

        # Rapid tilt changes = uncertainty
        if len(state.head_pose_history) >= 6:
            cutoff = timestamp - 1.0
            recent_rolls = [r for t, p, y, r in state.head_pose_history if t >= cutoff]
            if len(recent_rolls) >= 3:
                roll_range = max(recent_rolls) - min(recent_rolls)
                if roll_range > HEAD_TILT_RAPID_CHANGE:
                    state.head_tilt_events.append((timestamp, {
                        "roll_range": round(roll_range, 1),
                        "direction": "oscillating",
                        "interpretation": "uncertainty",
                    }))

    def _detect_chin_raise(self, state: BehavioralState, timestamp: float):
        """
        Detect chin raise (contempt/superiority) from head pitch.

        Sustained pitch < -10° = chin up, looking down at others.
        Combined with narrowed eyes = strong dominance signal.
        """
        if len(state.head_pose_history) < 5:
            return

        latest = state.head_pose_history[-1]
        _, pitch, _, _ = latest

        if pitch > CHIN_RAISE_PITCH_THRESHOLD:
            return  # Chin not raised

        # Check if sustained over last 1s
        cutoff = timestamp - 1.0
        recent_pitches = [p for t, p, y, r in state.head_pose_history if t >= cutoff]
        if len(recent_pitches) < 2:
            return
        if not all(p < CHIN_RAISE_PITCH_THRESHOLD for p in recent_pitches):
            return

        # Cooldown
        if state.chin_raise_events and timestamp - state.chin_raise_events[-1][0] < 5.0:
            return

        # Check for narrowed eyes (strengthens the signal)
        narrowed_eyes = False
        if state.baseline_ear is not None and state._ear_history:
            recent_ear = [e for t, e in state._ear_history if t >= cutoff]
            if recent_ear:
                avg_ear = sum(recent_ear) / len(recent_ear)
                if avg_ear / state.baseline_ear < EYE_NARROW_RATIO:
                    narrowed_eyes = True

        interpretation = "contempt_superiority"
        if narrowed_eyes:
            interpretation = "strong_dominance"

        state.chin_raise_events.append((timestamp, {
            "pitch": round(pitch, 1),
            "narrowed_eyes": narrowed_eyes,
            "interpretation": interpretation,
        }))

    def _update_emotional_contagion(self, source_pid: int, state: BehavioralState,
                                    timestamp: float):
        """
        Track emotional contagion: when one person shows an emotion, measure
        how quickly others mirror it.

        Updates class-level contagion tracking.
        """
        # Determine current emotion state from recent signals
        emotion = self._classify_current_emotion(state, timestamp)
        if emotion is None:
            return

        prev = self._last_emotion_state.get(source_pid)
        is_new_emotion = prev is None or prev[1] != emotion or timestamp - prev[0] > 5.0
        self._last_emotion_state[source_pid] = (timestamp, emotion)

        if not is_new_emotion:
            return

        # Check if this emotion appeared in another person recently (we are the follower)
        for other_pid, (other_ts, other_emotion) in self._last_emotion_state.items():
            if other_pid == source_pid:
                continue
            if other_emotion != emotion:
                continue

            latency = timestamp - other_ts
            if 0.5 < latency < CONTAGION_WINDOW:
                # source_pid caught the emotion from other_pid
                # Cooldown check
                if (self._contagion_events and
                        timestamp - self._contagion_events[-1]["timestamp"] < CONTAGION_COOLDOWN):
                    return

                self._contagion_events.append({
                    "timestamp": timestamp,
                    "source_pid": other_pid,
                    "emotion": emotion,
                    "catcher_pid": source_pid,
                    "latency": round(latency, 2),
                })

                # Update susceptibility (catcher) and influence (source)
                if source_pid not in self._contagion_susceptibility:
                    self._contagion_susceptibility[source_pid] = []
                self._contagion_susceptibility[source_pid].append(latency)

                self._contagion_influence[other_pid] = self._contagion_influence.get(other_pid, 0) + 1
                break

    def _classify_current_emotion(self, state: BehavioralState, timestamp: float) -> Optional[str]:
        """Classify the dominant current emotion from recent behavioral signals."""
        window = 2.0
        cutoff = timestamp - window

        if self._has_recent(state.duchenne_smile_events, timestamp, window):
            return "genuine_smile"
        if self._has_recent(state.social_smile_events, timestamp, window):
            return "social_smile"

        # Check mouth corners for frown
        if len(state.mouth_corner_history) >= 3:
            recent = [(t, ly, ry) for t, ly, ry in state.mouth_corner_history if t >= cutoff]
            if len(recent) >= 2:
                avg_left = sum(ly for _, ly, _ in recent) / len(recent)
                avg_right = sum(ry for _, _, ry in recent) / len(recent)
                # Elevated y = corners down = frown (in image coords)
                if len(state.mouth_corner_history) >= 10:
                    older = list(state.mouth_corner_history)[:len(state.mouth_corner_history) // 2]
                    if older:
                        older_left = sum(ly for _, ly, _ in older) / len(older)
                        if avg_left - older_left > 3.0:
                            return "frown"

        if self._has_recent(state.brow_lower_events, timestamp, window):
            return "brow_furrow"

        return None

    def _detect_emotion_suppression(self, state: BehavioralState, flat: np.ndarray,
                                    timestamp: float):
        """
        Detect emotion suppression: brief landmark deviation spike (0.1-0.3s)
        followed by rapid return to neutral + residual tension.
        """
        if len(state.landmark_history) < 10:
            return

        # Compute deviation from rolling average of last 2s
        cutoff = timestamp - 2.0
        recent_landmarks = [(t, lm) for t, lm in state.landmark_history if t >= cutoff]
        if len(recent_landmarks) < 6:
            return

        # Compute mean landmark positions over the window
        mean_flat = np.mean([lm for _, lm in recent_landmarks], axis=0)
        deviation = float(np.mean(np.sqrt(np.sum((flat - mean_flat) ** 2, axis=1))))
        state._landmark_deviation_history.append((timestamp, deviation))

        if len(state._landmark_deviation_history) < 10:
            return

        # Cooldown
        if (state.emotion_suppression_events and
                timestamp - state.emotion_suppression_events[-1][0] < EMOTION_SUPPRESSION_COOLDOWN):
            return

        # Look for spike-then-correction pattern in last 1s
        spike_cutoff = timestamp - 1.0
        recent_devs = [(t, d) for t, d in state._landmark_deviation_history if t >= spike_cutoff]
        if len(recent_devs) < 4:
            return

        devs = [d for _, d in recent_devs]
        avg_dev = sum(devs) / len(devs)
        max_dev = max(devs)
        max_idx = devs.index(max_dev)

        # Spike must be > 2x average and not at the end (must have correction after)
        if max_dev < avg_dev * 2.5 or max_idx >= len(devs) - 2:
            return

        # Check correction: deviation after spike drops to near baseline
        post_spike_devs = devs[max_idx + 1:]
        if post_spike_devs and max(post_spike_devs) < max_dev * 0.5:
            # Check spike duration was brief (0.1-0.3s)
            spike_time = recent_devs[max_idx][0]
            correction_time = recent_devs[max_idx + 1][0]
            duration = correction_time - spike_time
            if EMOTION_SUPPRESSION_DURATION[0] <= duration <= EMOTION_SUPPRESSION_DURATION[1]:
                # Check for residual tension (lip compression or jaw tension shortly after)
                residual = "none"
                for t, _ in state.lip_compression_events:
                    if 0 < t - correction_time < 1.5:
                        residual = "lip_compression"
                        break
                if residual == "none":
                    for t, _ in state.jaw_tension_events:
                        if 0 < t - correction_time < 1.5:
                            residual = "jaw_tension"
                            break

                suppressed_type = "unknown"
                # Try to identify what was suppressed based on mouth corners at spike
                if max_idx < len(recent_devs):
                    spike_ts = recent_devs[max_idx][0]
                    for t, ly, ry in state.mouth_corner_history:
                        if abs(t - spike_ts) < 0.2:
                            # Check direction: both corners up = suppressed smile, down = suppressed displeasure
                            if len(state.mouth_corner_history) >= 5:
                                avg_ly = sum(y for _, y, _ in list(state.mouth_corner_history)[-5:]) / 5
                                if ly < avg_ly - 2.0:
                                    suppressed_type = "smile"
                                elif ly > avg_ly + 2.0:
                                    suppressed_type = "displeasure"
                            break

                state.emotion_suppression_events.append((timestamp, {
                    "suppressed_emotion": suppressed_type,
                    "spike_magnitude": round(max_dev, 2),
                    "residual_tension": residual,
                }))

    def _detect_eye_widening(self, state: BehavioralState, ear: float, timestamp: float):
        """
        Pupil dilation proxy: detect eye widening (EAR increase above baseline).

        Wider eyes = interest/arousal/surprise.
        """
        if state.baseline_ear is None or state.baseline_ear <= 0:
            return

        ratio = ear / state.baseline_ear

        if ratio > EYE_WIDENING_RATIO:
            if not state.eye_widening_events or timestamp - state.eye_widening_events[-1][0] > 2.0:
                # Determine what they might be looking at
                gaze_target = None
                if state.head_pose_history:
                    latest_pose = state.head_pose_history[-1]
                    gaze_target = round(latest_pose[2], 1)  # yaw as proxy for gaze direction

                state.eye_widening_events.append((timestamp, {
                    "ear_ratio": round(ratio, 2),
                    "gaze_yaw": gaze_target,
                }))

    def _detect_gaze_breaks(self, observer_pid: int, head_pose: list,
                            all_face_positions: Dict[int, Tuple[float, float]],
                            timestamp: float):
        """
        Track who breaks eye contact first during mutual gaze.

        The person who breaks gaze first = lower status/comfort.
        """
        state = self._get_state(observer_pid)
        target = self._estimate_gaze_target(
            observer_pid, head_pose, state.last_bbox_center, all_face_positions
        )

        # Check all existing mutual gazes involving this person
        keys_to_remove = []
        for (pid_a, pid_b), start_ts in list(self._mutual_gaze_starts.items()):
            if observer_pid not in (pid_a, pid_b):
                continue

            other_pid = pid_b if observer_pid == pid_a else pid_a

            # Check if observer is still looking at the other person
            still_looking = (target == other_pid)

            if not still_looking:
                # Observer broke gaze — record if duration was significant
                duration = timestamp - start_ts
                if duration >= MUTUAL_GAZE_MIN_DURATION:
                    self._gaze_break_events.append({
                        "timestamp": timestamp,
                        "person_who_broke": observer_pid,
                        "person_who_held": other_pid,
                        "duration": round(duration, 2),
                    })
                keys_to_remove.append((pid_a, pid_b))

        for k in keys_to_remove:
            self._mutual_gaze_starts.pop(k, None)

        # Check if mutual gaze is starting
        if target is not None:
            # Is the target looking back at us?
            target_state = self._person_state.get(target)
            if target_state and target_state.head_pose_history:
                target_pose = [target_state.head_pose_history[-1][1],
                               target_state.head_pose_history[-1][2],
                               target_state.head_pose_history[-1][3]]
                target_center = target_state.last_bbox_center
                reverse_target = self._estimate_gaze_target(
                    target, target_pose, target_center, all_face_positions
                )
                if reverse_target == observer_pid:
                    pair_key = (min(observer_pid, target), max(observer_pid, target))
                    if pair_key not in self._mutual_gaze_starts:
                        self._mutual_gaze_starts[pair_key] = timestamp

    def compute_verbal_physical_mismatch(self, person_id: int,
                                         verbal_sentiment: str) -> dict:
        """
        Compare verbal sentiment with concurrent behavioral signals.

        Args:
            person_id: person identifier
            verbal_sentiment: "positive", "negative", or "neutral"

        Returns:
            dict with mismatch_score (0-100) and description.
        """
        state = self._person_state.get(person_id)
        if state is None:
            return {"mismatch_score": 0, "description": "No behavioral data available"}

        now = state.last_update
        window = 5.0  # look at signals within 5s of utterance

        # Gather concurrent behavioral signals
        discomfort_signals = (
            self._has_recent(state.lip_compression_events, now, window)
            + self._has_recent(state.jaw_tension_events, now, window)
            + self._has_recent(state.gaze_aversion_events, now, window)
            + self._has_recent(state.freeze_events, now, window)
        )
        agreement_signals = (
            self._has_recent(state.nod_events, now, window)
            + self._has_recent(state.eyebrow_flash_events, now, window)
            + self._has_recent(state.lean_forward_events, now, window)
        )
        genuine_positive = self._has_recent(state.duchenne_smile_events, now, window)
        social_smile = self._has_recent(state.social_smile_events, now, window)
        skepticism = (
            self._has_recent(state.head_shake_events, now, window)
            + self._has_recent(state.asymmetric_expression_events, now, window)
            + self._has_recent(state.brow_lower_events, now, window)
        )

        mismatch_score = 0
        descriptions = []

        if verbal_sentiment == "positive":
            # Positive speech + discomfort signals = mismatch
            if discomfort_signals >= 2:
                mismatch_score += 35
                descriptions.append("discomfort signals contradict positive statement")
            if skepticism >= 2:
                mismatch_score += 25
                descriptions.append("skepticism signals during positive speech")
            if social_smile and not genuine_positive:
                mismatch_score += 20
                descriptions.append("social smile only — no genuine positive affect")
            if self._has_recent(state.emotion_suppression_events, now, window):
                mismatch_score += 15
                descriptions.append("emotion suppression detected during statement")

        elif verbal_sentiment == "negative":
            # Negative speech + genuine smile = mismatch
            if genuine_positive:
                mismatch_score += 40
                descriptions.append("genuine smile during negative statement — not truly upset")
            if agreement_signals >= 2 and not skepticism:
                mismatch_score += 25
                descriptions.append("agreement body language during negative speech")
            if self._has_recent(state.duping_delight_events, now, window):
                mismatch_score += 30
                descriptions.append("duping delight detected — possible enjoyment of deception")

        elif verbal_sentiment == "neutral":
            # Neutral speech + strong emotional signals = hidden emotions
            if discomfort_signals >= 3:
                mismatch_score += 30
                descriptions.append("strong discomfort during neutral statement")
            if genuine_positive:
                mismatch_score += 15
                descriptions.append("positive affect during neutral statement")
            if state.stress_score > 60:
                mismatch_score += 20
                descriptions.append("elevated stress despite neutral content")

        mismatch_score = min(100, mismatch_score)
        description = "; ".join(descriptions) if descriptions else "No significant mismatch detected"

        return {
            "mismatch_score": mismatch_score,
            "description": description,
            "verbal_sentiment": verbal_sentiment,
            "concurrent_flags": {
                "discomfort_signals": discomfort_signals,
                "agreement_signals": agreement_signals,
                "genuine_smile": genuine_positive,
                "social_smile_only": social_smile and not genuine_positive,
                "skepticism_signals": skepticism,
            },
        }

    # ── Score Computation ────────────────────────────────────────────

    def _recompute_scores(self, state: BehavioralState, timestamp: float):
        """Recompute rolling behavioral scores from accumulated signals."""
        window = NOISE_FILTER_WINDOW  # 30-second scoring window
        cutoff = timestamp - window

        # Helper: count events in window
        def _count(events, since=cutoff):
            return sum(1 for t, *_ in events if t >= since)

        # Noise filter: only count signal types that appear >= NOISE_FILTER_MIN_COUNT in window
        def _filtered_count(events, since=cutoff):
            c = _count(events, since)
            return c if c >= NOISE_FILTER_MIN_COUNT else 0

        # ── Discomfort score (0-100) ── (weights reduced ~30%)
        lip_count = _filtered_count(state.lip_compression_events)
        jaw_count = _filtered_count(state.jaw_tension_events)
        gaze_count = _filtered_count(state.gaze_aversion_events)
        freeze_count = _filtered_count(state.freeze_events)

        discomfort_raw = (
            lip_count * 8
            + jaw_count * 7
            + gaze_count * 6
            + freeze_count * 18
        )
        target_discomfort = min(100.0, discomfort_raw)
        # Smooth toward target
        state.discomfort_score += (target_discomfort - state.discomfort_score) * 0.15

        # ── Agreement score (0-100, 50=neutral) ── (weights reduced ~30%)
        nod_count = _filtered_count(state.nod_events)
        flash_count = _filtered_count(state.eyebrow_flash_events)
        lean_count = _filtered_count(state.lean_forward_events)
        shake_count = _filtered_count(state.head_shake_events)

        agreement_delta = (
            nod_count * 6
            + flash_count * 4
            + lean_count * 4
            - shake_count * 7
        )
        target_agreement = max(0.0, min(100.0, 50.0 + agreement_delta))
        state.agreement_score += (target_agreement - state.agreement_score) * 0.15

        # ── Skepticism score (0-100) ── (weights reduced ~30%)
        asym_count = _filtered_count(state.asymmetric_expression_events)
        brow_low_count = _filtered_count(state.brow_lower_events)
        chin_count = _filtered_count(state.chin_retreat_events)

        skepticism_raw = (
            shake_count * 7
            + asym_count * 6
            + brow_low_count * 5
            + chin_count * 4
        )
        target_skepticism = min(100.0, skepticism_raw)
        state.skepticism_score += (target_skepticism - state.skepticism_score) * 0.15

        # ── Confidence score (0-100, 50=neutral) ──
        # High confidence: low yaw/pitch variance + upright + calm
        confidence_signals = 50.0
        if len(state.head_pose_history) >= 5:
            recent_poses = [(t, p, y, r) for t, p, y, r in state.head_pose_history
                            if t >= cutoff]
            if len(recent_poses) >= 5:
                pitches = [p for _, p, _, _ in recent_poses]
                yaws = [y for _, _, y, _ in recent_poses]
                pitch_var = np.var(pitches) if pitches else 0
                yaw_var = np.var(yaws) if yaws else 0
                pose_stability = max(0, 100 - (pitch_var + yaw_var))

                # Face position in frame (higher = more upright posture)
                posture_score = 50.0
                if state.face_area_history:
                    recent_areas = [(t, a) for t, a in state.face_area_history if t >= cutoff]
                    if recent_areas and state.baseline_face_area and state.baseline_face_area > 0:
                        area_ratio = recent_areas[-1][1] / state.baseline_face_area
                        posture_score = min(100, max(0, 50 + (area_ratio - 1.0) * 100))

                # Movement variance (low = calm)
                calm_score = 50.0
                if state.movement_variance_history:
                    recent_var = [v for t, v in state.movement_variance_history if t >= cutoff]
                    if recent_var:
                        avg_var = sum(recent_var) / len(recent_var)
                        # Low variance (but not freeze-level) = confident calm
                        if FREEZE_VARIANCE_THRESHOLD < avg_var < 10.0:
                            calm_score = 80.0
                        elif avg_var >= 10.0:
                            calm_score = max(20.0, 70.0 - avg_var)

                confidence_signals = pose_stability * 0.4 + posture_score * 0.3 + calm_score * 0.3

        target_confidence = max(0.0, min(100.0, confidence_signals))
        state.confidence_score += (target_confidence - state.confidence_score) * 0.10

        # ── Stress score (0-100) ── (weights reduced ~30%)
        micro_count = _filtered_count(state.micro_expression_events)
        blink_elevated = sum(1 for t, d in state.blink_rate_events
                             if t >= cutoff and isinstance(d, dict) and "elevated" in d.get("interpretation", ""))
        stress_raw = (
            state.stress_score * 0.85  # decay existing stress
            + micro_count * 6
            + freeze_count * 10
            + lip_count * 4
            + blink_elevated * 4
        )
        state.stress_score = max(0.0, min(100.0, stress_raw))

        # ── Deception risk score (0-100) ── (weights reduced ~30%)
        duping_count = _filtered_count(state.duping_delight_events)
        suppression_count = _filtered_count(state.emotion_suppression_events)
        blink_suppressed = sum(1 for t, d in state.blink_rate_events
                               if t >= cutoff and isinstance(d, dict) and d.get("interpretation") == "suppressed")
        social_only = _count(state.social_smile_events) - _count(state.duchenne_smile_events)
        social_only = max(0, social_only)

        deception_raw = (
            duping_count * 21
            + suppression_count * 10
            + blink_suppressed * 7
            + social_only * 2
        )
        target_deception = min(100.0, deception_raw)
        state.deception_risk_score += (target_deception - state.deception_risk_score) * 0.15

        # ── Emotional influence score (0-100) — from class-level contagion data ──
        influence_count = self._contagion_influence.get(
            self._pid_from_state(state), 0)
        target_influence = min(100.0, influence_count * 15)
        state.emotional_influence_score += (target_influence - state.emotional_influence_score) * 0.10

        # ── Score decay toward neutral when no new signals ──
        # Track whether any signals were detected this window
        total_signals = (lip_count + jaw_count + gaze_count + freeze_count
                         + nod_count + flash_count + lean_count + shake_count
                         + asym_count + brow_low_count + chin_count
                         + micro_count + duping_count + suppression_count)
        if total_signals > 0:
            state._last_signal_time = timestamp

        time_since_signal = timestamp - state._last_signal_time
        if time_since_signal > 5.0:  # start decaying after 5s of silence
            decay_dt = min(time_since_signal, 1.0)  # cap decay per update to 1s worth
            # Discomfort decays toward 0
            state.discomfort_score = max(0.0, state.discomfort_score - DECAY_DISCOMFORT_PER_SEC * decay_dt)
            # Skepticism decays toward 0
            state.skepticism_score = max(0.0, state.skepticism_score - DECAY_SKEPTICISM_PER_SEC * decay_dt)
            # Agreement decays toward 50 (neutral)
            if state.agreement_score > 50.0:
                state.agreement_score = max(50.0, state.agreement_score - DECAY_AGREEMENT_PER_SEC * decay_dt)
            elif state.agreement_score < 50.0:
                state.agreement_score = min(50.0, state.agreement_score + DECAY_AGREEMENT_PER_SEC * decay_dt)
            # Stress decays toward 0
            state.stress_score = max(0.0, state.stress_score - DECAY_STRESS_PER_SEC * decay_dt)

        # ── Clamp all scores to [0, 100] ──
        state.discomfort_score = max(0.0, min(100.0, state.discomfort_score))
        state.agreement_score = max(0.0, min(100.0, state.agreement_score))
        state.confidence_score = max(0.0, min(100.0, state.confidence_score))
        state.stress_score = max(0.0, min(100.0, state.stress_score))
        state.skepticism_score = max(0.0, min(100.0, state.skepticism_score))
        state.deception_risk_score = max(0.0, min(100.0, state.deception_risk_score))
        state.emotional_influence_score = max(0.0, min(100.0, state.emotional_influence_score))

    # ── Insight Logging ──────────────────────────────────────────────

    def _log_insight(self, timestamp: float, states: list, signal: str, description: str):
        """Log a behavioral insight for later report generation."""
        self._insight_events.append({
            "timestamp": timestamp,
            "signal": signal,
            "description": description,
        })

    # ── Public API ───────────────────────────────────────────────────

    def get_behavioral_state(self, person_id: int) -> dict:
        """
        Get current behavioral assessment for a person.

        Returns dict with:
        - discomfort_score: 0-100
        - agreement_score: 0-100 (50=neutral)
        - confidence_score: 0-100 (50=neutral)
        - stress_score: 0-100
        - skepticism_score: 0-100
        - behavioral_flags: list of active flags
        - micro_expressions: list of detected micro-expressions in last 30s
        """
        state = self._person_state.get(person_id)
        if state is None:
            return {
                "discomfort_score": 0,
                "agreement_score": 50,
                "confidence_score": 50,
                "stress_score": 0,
                "skepticism_score": 0,
                "deception_risk_score": 0,
                "emotional_influence_score": 0,
                "behavioral_flags": [],
                "micro_expressions": [],
                "calibrated": False,
            }

        now = state.last_update
        window = 15.0  # flags active in last 15 seconds

        # Determine active behavioral flags
        flags = []
        if self._has_recent(state.lip_compression_events, now, window):
            flags.append("lip_compression")
        if self._has_recent(state.jaw_tension_events, now, window):
            flags.append("jaw_tension")
        if self._has_recent(state.gaze_aversion_events, now, window):
            flags.append("gaze_aversion")
        if self._has_recent(state.freeze_events, now, window):
            flags.append("freeze_response")
        if self._has_recent(state.nod_events, now, window):
            flags.append("nodding")
        if self._has_recent(state.head_shake_events, now, window):
            flags.append("head_shaking")
        if self._has_recent(state.eyebrow_flash_events, now, window):
            flags.append("eyebrow_flash")
        if self._has_recent(state.asymmetric_expression_events, now, window):
            flags.append("asymmetric_expression")
        if self._has_recent(state.brow_lower_events, now, window):
            flags.append("brow_lowering")
        if self._has_recent(state.chin_retreat_events, now, window):
            flags.append("chin_retreat")
        if self._has_recent(state.lean_forward_events, now, window):
            flags.append("leaning_forward")
        # New behavioral flags
        if self._has_recent(state.duchenne_smile_events, now, window):
            flags.append("duchenne_smile")
        if self._has_recent(state.social_smile_events, now, window):
            flags.append("social_smile")
        if self._has_recent(state.duping_delight_events, now, window):
            flags.append("duping_delight")
        if self._has_recent(state.head_tilt_events, now, window):
            latest_tilt = state.head_tilt_events[-1]
            detail = latest_tilt[1] if isinstance(latest_tilt[1], dict) else {}
            interp = detail.get("interpretation", "tilt")
            flags.append(f"head_tilt_{interp}")
        if self._has_recent(state.chin_raise_events, now, window):
            flags.append("chin_raise")
        if self._has_recent(state.emotion_suppression_events, now, window):
            flags.append("emotion_suppression")
        if self._has_recent(state.eye_widening_events, now, window):
            flags.append("eye_widening")
        if self._has_recent(state.blink_rate_events, now, window):
            latest_blink = state.blink_rate_events[-1]
            detail = latest_blink[1] if isinstance(latest_blink[1], dict) else {}
            interp = detail.get("interpretation", "abnormal")
            flags.append(f"blink_rate_{interp}")

        # Micro-expressions in last 30s
        micro_cutoff = now - 30.0
        micros = [
            {"timestamp": t, "type": detail}
            for t, detail in state.micro_expression_events
            if t >= micro_cutoff
        ]

        return {
            "discomfort_score": round(state.discomfort_score, 1),
            "agreement_score": round(state.agreement_score, 1),
            "confidence_score": round(state.confidence_score, 1),
            "stress_score": round(state.stress_score, 1),
            "skepticism_score": round(state.skepticism_score, 1),
            "deception_risk_score": round(state.deception_risk_score, 1),
            "emotional_influence_score": round(state.emotional_influence_score, 1),
            "behavioral_flags": flags,
            "micro_expressions": micros,
            "calibrated": state.baseline_samples >= FAST_BASELINE_SAMPLES,
            "fully_calibrated": state.baseline_samples >= BASELINE_SAMPLES,
        }

    @staticmethod
    def _has_recent(events: deque, now: float, window: float) -> bool:
        """Check if there are any events within the window."""
        if not events:
            return False
        return (now - events[-1][0]) < window

    def get_interpersonal_dynamics(self) -> dict:
        """
        Get relationship dynamics between all tracked people.

        Returns:
        - gaze_matrix: {observer_name: {target_name: pct_time}}
        - mirror_pairs: [(name_a, name_b, score)] sorted by score desc
        - dominance_ranking: [{name, gaze_hold, speaking_pct, space_pct}]
        - validation_targets: {speaker_name: {target_name: count}}
        - comfort_map: {pair_key: score}
        """
        now = time.time()
        window = 120.0  # last 2 minutes

        # ── Gaze matrix ──
        gaze_result = {}
        gaze_totals = {}  # observer_pid -> total gaze entries
        for (obs_pid, tgt_pid), entries in self._gaze_matrix.items():
            recent = [(t, c) for t, c in entries if now - t < window]
            if not recent:
                continue
            obs_name = self._person_names.get(obs_pid, f"Person_{obs_pid}")
            tgt_name = self._person_names.get(tgt_pid, f"Person_{tgt_pid}")

            if obs_name not in gaze_result:
                gaze_result[obs_name] = {}
            gaze_result[obs_name][tgt_name] = len(recent)
            gaze_totals[obs_name] = gaze_totals.get(obs_name, 0) + len(recent)

        # Convert counts to percentages
        for obs_name, targets in gaze_result.items():
            total = gaze_totals.get(obs_name, 1)
            for tgt_name in targets:
                targets[tgt_name] = round(targets[tgt_name] / total * 100, 1)

        # ── Mirror pairs ──
        mirror_pairs = []
        for (pid_a, pid_b), score in self._mirror_scores.items():
            name_a = self._person_names.get(pid_a, f"Person_{pid_a}")
            name_b = self._person_names.get(pid_b, f"Person_{pid_b}")
            mirror_pairs.append((name_a, name_b, round(score, 3)))
        mirror_pairs.sort(key=lambda x: x[2], reverse=True)

        # ── Dominance ranking ──
        dominance = []
        total_session_time = max(1.0, now - self._session_start)
        for pid, state in self._person_state.items():
            name = self._person_names.get(pid, f"Person_{pid}")

            # Gaze hold: how much total gaze others direct at this person
            gaze_received = 0
            for (obs, tgt), entries in self._gaze_matrix.items():
                if tgt == pid:
                    gaze_received += sum(1 for t, _ in entries if now - t < window)

            # Speaking percentage
            speaking_pct = (state.total_speaking_time / total_session_time * 100
                            if total_session_time > 0 else 0)

            # Space: average face area ratio to baseline
            space_pct = 50.0
            if state.baseline_face_area and state.baseline_face_area > 0 and state.face_area_history:
                recent_areas = [a for t, a in state.face_area_history if now - t < window]
                if recent_areas:
                    space_pct = sum(recent_areas) / len(recent_areas) / state.baseline_face_area * 50

            dominance.append({
                "name": name,
                "person_id": pid,
                "gaze_received": gaze_received,
                "speaking_pct": round(speaking_pct, 1),
                "space_score": round(space_pct, 1),
                "dominance_score": round(gaze_received * 0.4 + speaking_pct * 0.4 + space_pct * 0.2, 1),
            })
        dominance.sort(key=lambda x: x["dominance_score"], reverse=True)

        # ── Validation targets ──
        validation = {}
        for pid, state in self._person_state.items():
            name = self._person_names.get(pid, f"Person_{pid}")
            targets = {}
            for t, target_pid in state.post_speech_gaze_targets:
                if now - t < window:
                    tgt_name = self._person_names.get(target_pid, f"Person_{target_pid}")
                    targets[tgt_name] = targets.get(tgt_name, 0) + 1
            if targets:
                validation[name] = targets

        # ── Comfort map ──
        comfort_map = {}
        for (pid_a, pid_b), mirror_score in self._mirror_scores.items():
            name_a = self._person_names.get(pid_a, f"Person_{pid_a}")
            name_b = self._person_names.get(pid_b, f"Person_{pid_b}")

            # Comfort = mirroring + mutual gaze
            mutual_gaze = 0.0
            ab_entries = self._gaze_matrix.get((pid_a, pid_b), deque())
            ba_entries = self._gaze_matrix.get((pid_b, pid_a), deque())
            ab_recent = sum(1 for t, _ in ab_entries if now - t < window)
            ba_recent = sum(1 for t, _ in ba_entries if now - t < window)
            mutual_gaze = min(ab_recent, ba_recent) / max(1, max(ab_recent, ba_recent))

            comfort = mirror_score * 0.6 + mutual_gaze * 0.4
            pair_key = f"{name_a} <-> {name_b}"
            comfort_map[pair_key] = round(comfort, 3)

        return {
            "gaze_matrix": gaze_result,
            "mirror_pairs": mirror_pairs,
            "dominance_ranking": dominance,
            "validation_targets": validation,
            "comfort_map": comfort_map,
        }

    def get_moment_context(self, person_id: int, timestamp: float) -> dict:
        """
        Get detailed behavioral context at a specific moment.
        Used for cross-referencing with transcript utterances.

        Returns what the person was doing behaviorally at that exact time.
        """
        state = self._person_state.get(person_id)
        if state is None:
            return {"available": False}

        tolerance = 1.0  # ±1 second window around the timestamp

        # Head pose at moment
        pose_at = None
        for t, p, y, r in state.head_pose_history:
            if abs(t - timestamp) < tolerance:
                pose_at = {"pitch": round(p, 1), "yaw": round(y, 1), "roll": round(r, 1)}
                break

        # Active signals near this moment
        signals = []
        event_sources = [
            (state.lip_compression_events, "lip_compression"),
            (state.jaw_tension_events, "jaw_tension"),
            (state.gaze_aversion_events, "gaze_aversion"),
            (state.freeze_events, "freeze_response"),
            (state.nod_events, "nodding"),
            (state.head_shake_events, "head_shaking"),
            (state.eyebrow_flash_events, "eyebrow_flash"),
            (state.asymmetric_expression_events, "asymmetric_expression"),
            (state.brow_lower_events, "brow_lowering"),
            (state.chin_retreat_events, "chin_retreat"),
            (state.lean_forward_events, "leaning_forward"),
            (state.duchenne_smile_events, "duchenne_smile"),
            (state.social_smile_events, "social_smile"),
            (state.duping_delight_events, "duping_delight"),
            (state.head_tilt_events, "head_tilt"),
            (state.chin_raise_events, "chin_raise"),
            (state.emotion_suppression_events, "emotion_suppression"),
            (state.eye_widening_events, "eye_widening"),
        ]
        for events, label in event_sources:
            for t, *_ in events:
                if abs(t - timestamp) < tolerance:
                    signals.append(label)
                    break

        # Micro-expressions near moment
        micros = []
        for t, detail in state.micro_expression_events:
            if abs(t - timestamp) < tolerance:
                micros.append(detail)

        # Movement level at moment
        movement_level = "unknown"
        for t, v in state.movement_variance_history:
            if abs(t - timestamp) < tolerance:
                if v < FREEZE_VARIANCE_THRESHOLD:
                    movement_level = "frozen"
                elif v < 5.0:
                    movement_level = "calm"
                elif v < 20.0:
                    movement_level = "normal"
                else:
                    movement_level = "agitated"
                break

        return {
            "available": True,
            "person_id": person_id,
            "name": self._person_names.get(person_id, f"Person_{person_id}"),
            "timestamp": timestamp,
            "head_pose": pose_at,
            "active_signals": signals,
            "micro_expressions": micros,
            "movement_level": movement_level,
            "was_speaking": state.is_speaking,
            "scores": {
                "discomfort": round(state.discomfort_score, 1),
                "agreement": round(state.agreement_score, 1),
                "confidence": round(state.confidence_score, 1),
                "stress": round(state.stress_score, 1),
                "skepticism": round(state.skepticism_score, 1),
            },
        }

    def generate_insights(self) -> list:
        """
        Generate natural language behavioral insights.

        Returns list of insight dicts with:
        - timestamp, involved_people, signal, interpretation, recommendation
        """
        now = time.time()
        cutoff = now - INSIGHT_WINDOW
        insights = []

        for pid, state in self._person_state.items():
            name = self._person_names.get(pid, f"Person_{pid}")
            bs = self.get_behavioral_state(pid)

            # High discomfort
            if bs["discomfort_score"] > 60:
                flags = bs["behavioral_flags"]
                detail = ", ".join(f.replace("_", " ") for f in flags if f in (
                    "lip_compression", "jaw_tension", "gaze_aversion", "freeze_response"))
                if detail:
                    insights.append({
                        "timestamp": now,
                        "involved_people": [name],
                        "signal": "high_discomfort",
                        "interpretation": f"{name} is showing discomfort signals ({detail})",
                        "recommendation": f"Consider checking in with {name} — they may have unspoken concerns",
                        "severity": "high",
                    })

            # Sustained disagreement
            if bs["skepticism_score"] > 50 and bs["agreement_score"] < 40:
                insights.append({
                    "timestamp": now,
                    "involved_people": [name],
                    "signal": "disagreement",
                    "interpretation": f"{name} shows signs of disagreement (head shaking, asymmetric expressions)",
                    "recommendation": f"Probe {name}'s perspective — body language suggests unvoiced objections",
                    "severity": "medium",
                })

            # Micro-expressions detected
            if bs["micro_expressions"]:
                latest_micro = bs["micro_expressions"][-1]
                micro_type = latest_micro.get("type", "unknown")
                insights.append({
                    "timestamp": latest_micro.get("timestamp", now),
                    "involved_people": [name],
                    "signal": f"micro_expression_{micro_type}",
                    "interpretation": f"{name} showed a micro-expression ({micro_type.replace('_', ' ')})",
                    "recommendation": "May indicate masked emotion — watch for follow-up signals",
                    "severity": "low",
                })

            # High stress while speaking
            if bs["stress_score"] > 50 and state.is_speaking:
                insights.append({
                    "timestamp": now,
                    "involved_people": [name],
                    "signal": "stress_while_speaking",
                    "interpretation": f"{name} shows elevated stress indicators while speaking",
                    "recommendation": "They may be uncertain about what they're presenting — consider supportive follow-up",
                    "severity": "medium",
                })

            # Duping delight detected
            if self._has_recent(state.duping_delight_events, now, 30.0):
                insights.append({
                    "timestamp": now,
                    "involved_people": [name],
                    "signal": "duping_delight",
                    "interpretation": f"{name} showed duping delight — a suppressed smile followed by lip compression",
                    "recommendation": "This pattern is associated with concealment — verify claims made during this moment",
                    "severity": "high",
                })

            # Genuine vs social smile imbalance
            duchenne_count = len(state.duchenne_smile_events)
            social_count = len(state.social_smile_events)
            if social_count > 5 and duchenne_count == 0:
                insights.append({
                    "timestamp": now,
                    "involved_people": [name],
                    "signal": "no_genuine_smiles",
                    "interpretation": f"{name} has shown only social smiles (no genuine Duchenne smiles)",
                    "recommendation": f"{name} may be performing engagement without authentic positive affect",
                    "severity": "medium",
                })

            # Elevated deception risk
            if bs.get("deception_risk_score", 0) > 50:
                insights.append({
                    "timestamp": now,
                    "involved_people": [name],
                    "signal": "elevated_deception_risk",
                    "interpretation": f"{name} has elevated deception risk signals (score: {bs['deception_risk_score']})",
                    "recommendation": "Multiple concealment indicators detected — consider verification of statements",
                    "severity": "high",
                })

            # Chin raise / dominance display
            if self._has_recent(state.chin_raise_events, now, 30.0):
                latest = state.chin_raise_events[-1]
                detail = latest[1] if isinstance(latest[1], dict) else {}
                if detail.get("interpretation") == "strong_dominance":
                    insights.append({
                        "timestamp": now,
                        "involved_people": [name],
                        "signal": "strong_dominance_display",
                        "interpretation": f"{name} is displaying chin raise with narrowed eyes — strong dominance/contempt signal",
                        "recommendation": "This may indicate superiority feelings — could affect group dynamics",
                        "severity": "medium",
                    })

            # Blink rate anomaly while speaking
            blink_speaking = [
                d for t, d in state.blink_rate_events
                if now - t < 30.0 and isinstance(d, dict) and d.get("interpretation") == "elevated_while_speaking"
            ]
            if len(blink_speaking) >= 2:
                insights.append({
                    "timestamp": now,
                    "involved_people": [name],
                    "signal": "cognitive_load_while_speaking",
                    "interpretation": f"{name} has elevated blink rate while speaking — cognitive load indicator",
                    "recommendation": "They may be constructing responses rather than recalling — probe further",
                    "severity": "medium",
                })

            # Emotion suppression
            if len(state.emotion_suppression_events) >= 2:
                recent_suppressions = [
                    d for t, d in state.emotion_suppression_events if now - t < 60.0
                ]
                if len(recent_suppressions) >= 2:
                    insights.append({
                        "timestamp": now,
                        "involved_people": [name],
                        "signal": "repeated_emotion_suppression",
                        "interpretation": f"{name} has suppressed emotional reactions multiple times",
                        "recommendation": f"{name} is actively managing their expression — true feelings may differ from displayed affect",
                        "severity": "medium",
                    })

        # Interpersonal insights
        dynamics = self.get_interpersonal_dynamics()

        # Validation seeking patterns
        for speaker, targets in dynamics.get("validation_targets", {}).items():
            if targets:
                top_target = max(targets, key=targets.get)
                count = targets[top_target]
                if count >= 3:
                    insights.append({
                        "timestamp": now,
                        "involved_people": [speaker, top_target],
                        "signal": "validation_seeking",
                        "interpretation": f"{speaker} consistently looks at {top_target} after speaking ({count} times)",
                        "recommendation": f"{speaker} may be seeking approval from {top_target} — consider power dynamics",
                        "severity": "medium",
                    })

        # Low comfort pairs (tension)
        for pair_key, score in dynamics.get("comfort_map", {}).items():
            if score < 0.2:
                names = pair_key.split(" <-> ")
                insights.append({
                    "timestamp": now,
                    "involved_people": names,
                    "signal": "low_rapport",
                    "interpretation": f"Low rapport detected between {pair_key} (minimal mirroring, low mutual gaze)",
                    "recommendation": "There may be tension or discomfort between these participants",
                    "severity": "low",
                })

        # Emotional contagion insights
        for pid, count in self._contagion_influence.items():
            if count >= 3:
                name = self._person_names.get(pid, f"Person_{pid}")
                insights.append({
                    "timestamp": now,
                    "involved_people": [name],
                    "signal": "high_emotional_influence",
                    "interpretation": f"{name}'s emotions have spread to others {count} times — high emotional influence",
                    "recommendation": f"{name} is an emotional leader in this group — their mood sets the tone",
                    "severity": "medium",
                })

        # Gaze break patterns — who consistently submits
        gaze_summary = self._get_gaze_break_summary()
        for name, data in gaze_summary.get("per_person", {}).items():
            if data["broke_first"] + data["held_gaze"] >= 3 and data["submission_ratio"] > 0.7:
                insights.append({
                    "timestamp": now,
                    "involved_people": [name],
                    "signal": "gaze_submission_pattern",
                    "interpretation": f"{name} consistently breaks eye contact first ({data['broke_first']}/{data['broke_first'] + data['held_gaze']} times)",
                    "recommendation": f"{name} may feel lower status or less comfortable in this group",
                    "severity": "low",
                })

        # Sort by severity (high first) then timestamp
        severity_order = {"high": 0, "medium": 1, "low": 2}
        insights.sort(key=lambda x: (severity_order.get(x.get("severity", "low"), 2), -x["timestamp"]))

        return insights

    def get_meeting_psychology_report(self) -> dict:
        """
        Generate end-of-meeting behavioral psychology report.

        Returns structured data suitable for GPT-4o to turn into a narrative brief.
        """
        now = time.time()
        session_duration = now - self._session_start
        dynamics = self.get_interpersonal_dynamics()

        # Per-person summaries
        person_reports = {}
        for pid, state in self._person_state.items():
            name = self._person_names.get(pid, f"Person_{pid}")
            bs = self.get_behavioral_state(pid)

            # Count events over entire session
            person_reports[name] = {
                "person_id": pid,
                "scores": {
                    "discomfort": bs["discomfort_score"],
                    "agreement": bs["agreement_score"],
                    "confidence": bs["confidence_score"],
                    "stress": bs["stress_score"],
                    "skepticism": bs["skepticism_score"],
                },
                "total_nods": len(state.nod_events),
                "total_head_shakes": len(state.head_shake_events),
                "total_lip_compressions": len(state.lip_compression_events),
                "total_gaze_aversions": len(state.gaze_aversion_events),
                "total_freeze_events": len(state.freeze_events),
                "total_eyebrow_flashes": len(state.eyebrow_flash_events),
                "total_micro_expressions": len(state.micro_expression_events),
                "total_asymmetric_expressions": len(state.asymmetric_expression_events),
                "total_duchenne_smiles": len(state.duchenne_smile_events),
                "total_social_smiles": len(state.social_smile_events),
                "total_duping_delight": len(state.duping_delight_events),
                "total_emotion_suppressions": len(state.emotion_suppression_events),
                "total_eye_widenings": len(state.eye_widening_events),
                "total_chin_raises": len(state.chin_raise_events),
                "total_head_tilts": len(state.head_tilt_events),
                "total_blinks": len(state.blink_events),
                "blink_rate_baseline": round(state.baseline_blink_rate, 1) if state.baseline_blink_rate else None,
                "speaking_time_pct": round(
                    state.total_speaking_time / max(1.0, session_duration) * 100, 1
                ),
                "behavioral_flags": bs["behavioral_flags"],
                "deception_risk_score": bs["deception_risk_score"],
                "emotional_influence_score": bs["emotional_influence_score"],
                "calibrated": bs["calibrated"],
            }

        # Hidden disagreements: moments where body language contradicted expected response
        hidden_disagreements = []
        for pid, state in self._person_state.items():
            name = self._person_names.get(pid, f"Person_{pid}")
            # Head shaking + nodding close together = ambivalence
            for t_shake, _ in state.head_shake_events:
                for t_nod, _ in state.nod_events:
                    if abs(t_shake - t_nod) < 5.0:
                        hidden_disagreements.append({
                            "timestamp": t_shake,
                            "person": name,
                            "signal": "ambivalent_head_movement",
                            "detail": "Showed both nodding and shaking within 5 seconds — possible ambivalence",
                        })
                        break

            # Lip compression while nodding = agreeing but uncomfortable
            for t_lip, _ in state.lip_compression_events:
                for t_nod, _ in state.nod_events:
                    if abs(t_lip - t_nod) < 3.0:
                        hidden_disagreements.append({
                            "timestamp": t_lip,
                            "person": name,
                            "signal": "reluctant_agreement",
                            "detail": "Nodding with lip compression — may be agreeing reluctantly",
                        })
                        break

        # Recommendations based on patterns
        recommendations = []
        for name, report in person_reports.items():
            scores = report["scores"]
            if scores["discomfort"] > 50:
                recommendations.append(
                    f"Follow up with {name} privately — sustained discomfort signals suggest unspoken concerns"
                )
            if scores["skepticism"] > 50 and scores["agreement"] < 40:
                recommendations.append(
                    f"{name} showed skepticism signals — consider revisiting decisions they were present for"
                )
            if scores["stress"] > 60:
                recommendations.append(
                    f"{name} showed elevated stress — they may benefit from additional support or clarity"
                )
            if report["total_micro_expressions"] > 3:
                recommendations.append(
                    f"{name} displayed multiple micro-expressions — emotions may not match stated positions"
                )
            if report.get("deception_risk_score", 0) > 40:
                recommendations.append(
                    f"{name} has elevated deception risk signals — duping delight or emotion suppression detected"
                )
            if report["total_duchenne_smiles"] == 0 and report["total_social_smiles"] > 5:
                recommendations.append(
                    f"{name} showed only social smiles, no genuine smiles — may be masking true feelings"
                )
            if report["total_chin_raises"] > 3:
                recommendations.append(
                    f"{name} displayed repeated chin-raise (superiority) signals — may be asserting dominance"
                )

        return {
            "session_duration_minutes": round(session_duration / 60, 1),
            "participant_count": len(self._person_state),
            "person_reports": person_reports,
            "power_dynamics": dynamics.get("dominance_ranking", []),
            "hidden_disagreements": hidden_disagreements,
            "relationship_map": dynamics.get("comfort_map", {}),
            "gaze_patterns": dynamics.get("gaze_matrix", {}),
            "validation_patterns": dynamics.get("validation_targets", {}),
            "mirror_pairs": dynamics.get("mirror_pairs", []),
            "emotional_contagion": self._get_contagion_summary(),
            "gaze_breaks": self._get_gaze_break_summary(),
            "recommendations": recommendations,
            "insights": self.generate_insights(),
        }

    def _get_contagion_summary(self) -> dict:
        """Summarize emotional contagion data for the report."""
        events = list(self._contagion_events)

        # Per-person susceptibility scores
        susceptibility = {}
        for pid, latencies in self._contagion_susceptibility.items():
            name = self._person_names.get(pid, f"Person_{pid}")
            avg_latency = sum(latencies) / len(latencies) if latencies else 0
            susceptibility[name] = {
                "times_caught": len(latencies),
                "avg_latency_seconds": round(avg_latency, 2),
                "contagion_score": round(min(100, len(latencies) * 20), 1),
            }

        # Per-person influence scores
        influence = {}
        for pid, count in self._contagion_influence.items():
            name = self._person_names.get(pid, f"Person_{pid}")
            influence[name] = {
                "times_spread": count,
                "influence_score": round(min(100, count * 15), 1),
            }

        return {
            "total_contagion_events": len(events),
            "susceptibility": susceptibility,
            "influence": influence,
            "recent_events": [
                {
                    "source": self._person_names.get(e["source_pid"], f"Person_{e['source_pid']}"),
                    "catcher": self._person_names.get(e["catcher_pid"], f"Person_{e['catcher_pid']}"),
                    "emotion": e["emotion"],
                    "latency": e["latency"],
                }
                for e in events[-10:]  # last 10 events
            ],
        }

    def _get_gaze_break_summary(self) -> dict:
        """Summarize gaze break data for the report."""
        breaks = list(self._gaze_break_events)

        # Count who breaks first most often
        break_counts = {}  # pid -> times broke first
        hold_counts = {}   # pid -> times held gaze
        for event in breaks:
            breaker = event["person_who_broke"]
            holder = event["person_who_held"]
            break_counts[breaker] = break_counts.get(breaker, 0) + 1
            hold_counts[holder] = hold_counts.get(holder, 0) + 1

        # Convert to names
        named_breaks = {}
        for pid, count in break_counts.items():
            name = self._person_names.get(pid, f"Person_{pid}")
            held = hold_counts.get(pid, 0)
            total = count + held
            named_breaks[name] = {
                "broke_first": count,
                "held_gaze": held,
                "submission_ratio": round(count / total, 2) if total > 0 else 0,
            }

        return {
            "total_gaze_breaks": len(breaks),
            "per_person": named_breaks,
            "recent_events": [
                {
                    "breaker": self._person_names.get(e["person_who_broke"], f"Person_{e['person_who_broke']}"),
                    "holder": self._person_names.get(e["person_who_held"], f"Person_{e['person_who_held']}"),
                    "duration": e["duration"],
                }
                for e in breaks[-10:]
            ],
        }

    def get_signal_history(self, person_id: int) -> list:
        """
        Get chronological list of all behavioral signals for a person.

        Returns list of dicts sorted by timestamp:
        [{"timestamp": float, "signal": str, "magnitude": float, "scores": dict}, ...]

        This feeds the person detail view in the tactical HUD.
        """
        state = self._person_state.get(person_id)
        if state is None:
            return []

        events = []

        # Helper to extract events from a deque
        def _collect(deque_obj, signal_type):
            for entry in deque_obj:
                ts = entry[0]
                magnitude = entry[1] if len(entry) > 1 else 0
                if isinstance(magnitude, dict):
                    detail = magnitude
                    mag_val = detail.get("magnitude", 0)
                else:
                    detail = None
                    mag_val = float(magnitude) if not isinstance(magnitude, (str, list)) else 0
                evt = {"timestamp": ts, "signal": signal_type, "magnitude": round(mag_val, 3)}
                if detail:
                    evt["detail"] = detail
                events.append(evt)

        # Collect all signal types
        _collect(state.lip_compression_events, "lip_compression")
        _collect(state.jaw_tension_events, "jaw_tension")
        _collect(state.gaze_aversion_events, "gaze_aversion")
        _collect(state.freeze_events, "freeze_response")
        _collect(state.nod_events, "nodding")
        _collect(state.head_shake_events, "head_shaking")
        _collect(state.eyebrow_flash_events, "eyebrow_flash")
        _collect(state.micro_expression_events, "micro_expression")
        _collect(state.asymmetric_expression_events, "asymmetric_expression")
        _collect(state.brow_lower_events, "brow_lowering")
        _collect(state.chin_retreat_events, "chin_retreat")
        _collect(state.lean_forward_events, "leaning_forward")
        _collect(state.duchenne_smile_events, "duchenne_smile")
        _collect(state.social_smile_events, "social_smile")
        _collect(state.duping_delight_events, "duping_delight")
        _collect(state.head_tilt_events, "head_tilt")
        _collect(state.chin_raise_events, "chin_raise")
        _collect(state.emotion_suppression_events, "emotion_suppression")
        _collect(state.eye_widening_events, "eye_widening")
        _collect(state.blink_rate_events, "blink_rate")

        # Sort chronologically
        events.sort(key=lambda e: e["timestamp"])

        # Attach rolling scores at each event's timestamp
        # (approximate: use current scores for simplicity since we don't store historical scores)
        current_scores = {
            "discomfort": round(state.discomfort_score, 1),
            "agreement": round(state.agreement_score, 1),
            "confidence": round(state.confidence_score, 1),
            "stress": round(state.stress_score, 1),
            "skepticism": round(state.skepticism_score, 1),
            "deception_risk": round(state.deception_risk_score, 1),
        }

        for evt in events:
            evt["scores"] = current_scores

        return events

    def reset(self):
        """Reset all state for a new session."""
        self._person_state.clear()
        self._person_names.clear()
        self._gaze_matrix.clear()
        self._mirror_scores.clear()
        self._insight_events.clear()
        self._contagion_events.clear()
        self._last_emotion_state.clear()
        self._contagion_susceptibility.clear()
        self._contagion_influence.clear()
        self._gaze_break_events.clear()
        self._mutual_gaze_starts.clear()
        self._session_start = time.time()
