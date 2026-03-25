"""
Meeting Mode Engine — Speaker detection, attention-to-speaker, reaction tracking.

Switches from "attention to screen" to "attention to conversation":
- Visual speaker detection via mouth movement + gaze
- Attention-to-speaker scoring (who is looking at the speaker)
- Reaction tracking (engagement/emotion snapshots per utterance)
- Key moment auto-flagging (significant engagement deltas during speech)
"""

import time
from collections import deque
from typing import Optional

import numpy as np

from engagement_engine import EngagementEngine


# ── Constants ────────────────────────────────────────────────────────────────
MOUTH_OPEN_THRESHOLD = 0.30        # Mouth aspect ratio above this = open
MOUTH_MOVEMENT_WINDOW = 2.0        # Seconds of mouth movement to detect speaking
MOUTH_MOVEMENT_MIN_VARIANCE = 0.01 # Minimum variance in mouth ratio = movement
SPEAKER_DEBOUNCE = 1.5             # Seconds of consistent mouth movement before declaring speaker
SPEAKER_SWITCH_DELAY = 2.0         # Seconds new speaker must be active before switching
SPEAKER_COOLDOWN = 3.0             # Seconds cooldown after speaker switch
SPEAKER_FORCE_SWITCH_CONF = 0.8    # Confidence threshold to bypass cooldown
ATTENTION_YAW_TOLERANCE = 25.0     # Degrees of yaw tolerance for "looking at speaker"
KEY_MOMENT_DELTA_THRESHOLD = 10.0  # Engagement delta threshold for key moments
REACTION_LOOKBACK = 10.0           # Seconds to look back for engagement delta
GROUP_SHIFT_THRESHOLD = 8.0        # Engagement delta for group shift detection
GROUP_SHIFT_MIN_PEOPLE = 2         # Min people for simultaneous shift
DISENGAGE_HIGH = 60.0              # Above this = engaged
DISENGAGE_LOW = 40.0               # Below this = disengaged

# Speaker confidence signal weights
SPEAKER_WEIGHT_MOUTH = 0.6
SPEAKER_WEIGHT_HEAD_STABILITY = 0.2
SPEAKER_WEIGHT_FACE_SIZE = 0.2


class SpeakerTurn:
    """Represents a single speaker turn."""
    __slots__ = ('person_id', 'name', 'started_at', 'ended_at')

    def __init__(self, person_id: int, name: str, started_at: float):
        self.person_id = person_id
        self.name = name
        self.started_at = started_at
        self.ended_at: Optional[float] = None

    def to_dict(self):
        return {
            "person_id": self.person_id,
            "name": self.name,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration": (self.ended_at or time.time()) - self.started_at,
        }


class Reaction:
    """Engagement/emotion reaction snapshot for one person during an utterance."""
    __slots__ = ('person_id', 'person_name', 'engagement_delta', 'emotion_before',
                 'emotion_after', 'engagement_score', 'timestamp')

    def __init__(self, person_id, person_name, engagement_delta, emotion_before,
                 emotion_after, engagement_score, timestamp):
        self.person_id = person_id
        self.person_name = person_name
        self.engagement_delta = engagement_delta
        self.emotion_before = emotion_before
        self.emotion_after = emotion_after
        self.engagement_score = engagement_score
        self.timestamp = timestamp

    def to_dict(self):
        return {
            "person_id": self.person_id,
            "person_name": self.person_name,
            "engagement_delta": round(self.engagement_delta, 1),
            "emotion_before": self.emotion_before,
            "emotion_after": self.emotion_after,
            "engagement_score": round(self.engagement_score, 1),
            "timestamp": self.timestamp,
        }


class KeyMoment:
    """Auto-flagged moment where body language significantly changed during speech."""
    __slots__ = ('person_id', 'person_name', 'engagement_delta', 'emotion',
                 'description', 'utterance_text', 'timestamp')

    def __init__(self, person_id, person_name, engagement_delta, emotion,
                 description, utterance_text, timestamp):
        self.person_id = person_id
        self.person_name = person_name
        self.engagement_delta = engagement_delta
        self.emotion = emotion
        self.description = description
        self.utterance_text = utterance_text
        self.timestamp = timestamp

    def to_dict(self):
        return {
            "person_id": self.person_id,
            "person_name": self.person_name,
            "engagement_delta": round(self.engagement_delta, 1),
            "emotion": self.emotion,
            "description": self.description,
            "utterance_text": self.utterance_text,
            "timestamp": self.timestamp,
        }


class MeetingEngine:
    """
    Manages meeting mode: speaker detection, attention-to-speaker,
    reaction tracking, and key moment flagging.
    """

    def __init__(self, engagement_engine: EngagementEngine):
        self._engagement = engagement_engine
        self._active = False

        # Per-person mouth movement tracking
        # person_id -> deque of (timestamp, mouth_ratio)
        self._mouth_history: dict[int, deque] = {}

        # Per-person head pose history (for stability computation)
        # person_id -> deque of (timestamp, yaw, pitch)
        self._head_pose_history: dict[int, deque] = {}

        # Per-person head pose (for attention-to-speaker)
        # person_id -> (bbox_center_x, last_yaw, last_pitch)
        self._person_poses: dict[int, dict] = {}

        # Per-person face size tracking (proxy for mic proximity)
        # person_id -> deque of (timestamp, face_area)
        self._face_size_history: dict[int, deque] = {}

        # Per-person engagement history for delta computation
        # person_id -> deque of (timestamp, score, emotion)
        self._engagement_history: dict[int, deque] = {}

        # Per-person head pose snapshots for reaction tracking
        # person_id -> deque of (timestamp, yaw, pitch)
        self._pose_snapshots: dict[int, deque] = {}

        # Speaker tracking
        self._current_speaker_id: Optional[int] = None
        self._current_speaker_name: Optional[str] = None
        self._speaker_since: float = 0.0
        self._speaker_turns: list[SpeakerTurn] = []
        self._last_speaker_change: float = 0.0
        # Per-person speaking confidence (0-1) for debouncing
        self._speaking_confidence: dict[int, deque] = {}
        # Candidate speaker tracking for switch delay
        self._candidate_speaker_id: Optional[int] = None
        self._candidate_since: float = 0.0

        # Reactions and key moments
        self._reactions: list[Reaction] = []
        self._key_moments: list[KeyMoment] = []

        # Name map
        self._name_map: dict[int, str] = {}

    @property
    def active(self) -> bool:
        return self._active

    def start(self):
        """Activate meeting mode."""
        self._active = True
        self._start_time = time.time()
        self.reset()

    def stop(self):
        """Deactivate meeting mode."""
        self._stop_time = time.time()
        # Close current speaker turn
        if self._current_speaker_id is not None and self._speaker_turns:
            self._speaker_turns[-1].ended_at = self._stop_time
        self._active = False

    def reset(self):
        """Clear all meeting state."""
        self._mouth_history.clear()
        self._head_pose_history.clear()
        self._person_poses.clear()
        self._face_size_history.clear()
        self._engagement_history.clear()
        self._pose_snapshots.clear()
        self._current_speaker_id = None
        self._current_speaker_name = None
        self._speaker_since = 0.0
        self._speaker_turns = []
        self._last_speaker_change = 0.0
        self._speaking_confidence.clear()
        self._candidate_speaker_id = None
        self._candidate_since = 0.0
        self._reactions = []
        self._key_moments = []
        self._name_map.clear()

    # ── Update (called per frame per face) ──────────────────────────────────

    def update(
        self,
        person_id: int,
        name: str,
        bbox: list,
        head_pose: Optional[list],
        mouth_ratio: Optional[float],
        emotion: str,
        engagement_score: float,
        timestamp: float,
    ):
        """
        Ingest a new observation for meeting mode processing.
        Called from _process_and_score for each detected face.
        """
        if not self._active:
            return

        self._name_map[person_id] = name

        # Track mouth movement
        if person_id not in self._mouth_history:
            self._mouth_history[person_id] = deque(maxlen=150)
        if mouth_ratio is not None:
            self._mouth_history[person_id].append((timestamp, mouth_ratio))

        # Track head pose history for stability computation
        if head_pose is not None:
            if person_id not in self._head_pose_history:
                self._head_pose_history[person_id] = deque(maxlen=150)
            self._head_pose_history[person_id].append(
                (timestamp, head_pose[1] if head_pose else 0.0,
                 head_pose[0] if head_pose else 0.0)
            )

        # Track head pose and bbox center
        bbox_cx = (bbox[0] + bbox[2]) / 2.0
        self._person_poses[person_id] = {
            "bbox_cx": bbox_cx,
            "bbox_cy": (bbox[1] + bbox[3]) / 2.0,
            "yaw": head_pose[1] if head_pose else 0.0,
            "pitch": head_pose[0] if head_pose else 0.0,
        }

        # Track face size (proxy for mic proximity)
        face_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        if person_id not in self._face_size_history:
            self._face_size_history[person_id] = deque(maxlen=100)
        self._face_size_history[person_id].append((timestamp, face_area))

        # Track head pose snapshots for reaction tracking
        if head_pose is not None:
            if person_id not in self._pose_snapshots:
                self._pose_snapshots[person_id] = deque(maxlen=300)
            self._pose_snapshots[person_id].append(
                (timestamp, head_pose[1], head_pose[0])
            )

        # Track engagement history for delta computation
        if person_id not in self._engagement_history:
            self._engagement_history[person_id] = deque(maxlen=600)
        self._engagement_history[person_id].append(
            (timestamp, engagement_score, emotion)
        )

        # Detect speaker
        self._update_speaker(timestamp)

    def _compute_speaker_confidence(self, pid: int, now: float) -> float:
        """Compute speaking confidence (0-1) for a person using multi-signal approach.

        Combines:
        - Mouth movement variance (weight 0.6)
        - Head stability (weight 0.2)
        - Face size as proxy for proximity to mic (weight 0.2)
        """
        # ── Signal 1: Mouth movement variance ──
        mouth_score = 0.0
        mouth_history = self._mouth_history.get(pid)
        if mouth_history:
            cutoff = now - MOUTH_MOVEMENT_WINDOW
            recent = [(t, r) for t, r in mouth_history if t >= cutoff]
            if len(recent) >= 4:
                ratios = [r for _, r in recent]
                mean_ratio = sum(ratios) / len(ratios)
                variance = sum((r - mean_ratio) ** 2 for r in ratios) / len(ratios)
                open_frames = sum(1 for r in ratios if r > MOUTH_OPEN_THRESHOLD)
                open_ratio = open_frames / len(ratios)

                # Normalize: variance > 0.02 is strong speaking signal
                if variance > MOUTH_MOVEMENT_MIN_VARIANCE and open_ratio > 0.2:
                    mouth_score = min(1.0, (variance / 0.03) * open_ratio)

        # ── Signal 2: Head stability ──
        head_score = 0.0
        head_history = self._head_pose_history.get(pid)
        if head_history:
            cutoff = now - MOUTH_MOVEMENT_WINDOW
            recent = [(t, y, p) for t, y, p in head_history if t >= cutoff]
            if len(recent) >= 4:
                yaws = [y for _, y, _ in recent]
                pitches = [p for _, _, p in recent]
                yaw_var = sum((y - sum(yaws) / len(yaws)) ** 2 for y in yaws) / len(yaws)
                pitch_var = sum((p - sum(pitches) / len(pitches)) ** 2 for p in pitches) / len(pitches)
                total_var = yaw_var + pitch_var
                # Low variance = stable = more likely speaking
                # Speakers tend to look steadily at audience/camera
                if total_var < 5:
                    head_score = 1.0
                elif total_var < 20:
                    head_score = max(0.0, 1.0 - (total_var - 5) / 15.0)
                # Penalize looking down
                avg_pitch = sum(pitches) / len(pitches)
                if avg_pitch < -25:
                    head_score *= 0.2

        # ── Signal 3: Face size (proximity proxy) ──
        face_score = 0.0
        face_history = self._face_size_history.get(pid)
        if face_history and len(face_history) >= 2:
            # Compare to all tracked faces — larger = closer to camera/mic
            all_sizes = []
            for fh in self._face_size_history.values():
                if fh:
                    all_sizes.append(fh[-1][1])
            if all_sizes:
                max_size = max(all_sizes)
                current_size = face_history[-1][1]
                if max_size > 0:
                    face_score = current_size / max_size  # 0-1 relative to largest

        # ── Combine signals ──
        confidence = (
            SPEAKER_WEIGHT_MOUTH * mouth_score
            + SPEAKER_WEIGHT_HEAD_STABILITY * head_score
            + SPEAKER_WEIGHT_FACE_SIZE * face_score
        )
        return min(1.0, max(0.0, confidence))

    def _update_speaker(self, now: float):
        """Determine who is currently speaking using multi-signal confidence + debouncing."""
        # Compute confidence for all tracked people
        best_pid = None
        best_conf = 0.0

        for pid in self._mouth_history:
            conf = self._compute_speaker_confidence(pid, now)

            # Store confidence history for debouncing
            if pid not in self._speaking_confidence:
                self._speaking_confidence[pid] = deque(maxlen=60)
            self._speaking_confidence[pid].append((now, conf))

            # Check debounce: require SPEAKER_DEBOUNCE seconds of consistent activity
            debounce_cutoff = now - SPEAKER_DEBOUNCE
            recent_confs = [c for t, c in self._speaking_confidence[pid] if t >= debounce_cutoff]
            if len(recent_confs) < 3:
                continue

            avg_conf = sum(recent_confs) / len(recent_confs)
            # Must have consistently above-threshold confidence
            if avg_conf > 0.3 and avg_conf > best_conf:
                best_conf = avg_conf
                best_pid = pid

        # ── Speaker switching logic with cooldown and delay ──
        if best_pid == self._current_speaker_id:
            # Same speaker, reset candidate
            self._candidate_speaker_id = None
            return

        if best_pid is None:
            # No one speaking — only clear after a pause
            if self._current_speaker_id is not None:
                time_since_change = now - self._last_speaker_change
                if time_since_change > SPEAKER_COOLDOWN:
                    # Close current speaker turn
                    if self._speaker_turns:
                        self._speaker_turns[-1].ended_at = now
                    self._current_speaker_id = None
                    self._current_speaker_name = None
                    self._last_speaker_change = now
                    self._candidate_speaker_id = None
            return

        # New speaker detected — apply cooldown and switch delay
        time_since_last_switch = now - self._last_speaker_change

        # High confidence bypasses cooldown
        if best_conf >= SPEAKER_FORCE_SWITCH_CONF:
            self._switch_speaker(best_pid, now)
            return

        # Normal cooldown check
        if time_since_last_switch < SPEAKER_COOLDOWN:
            return

        # Track candidate for switch delay
        if self._candidate_speaker_id != best_pid:
            self._candidate_speaker_id = best_pid
            self._candidate_since = now
            return

        # Candidate must be active for SPEAKER_SWITCH_DELAY
        if now - self._candidate_since >= SPEAKER_SWITCH_DELAY:
            self._switch_speaker(best_pid, now)

    def _switch_speaker(self, new_pid: int, now: float):
        """Switch to a new speaker."""
        # Close previous speaker turn
        if self._current_speaker_id is not None and self._speaker_turns:
            self._speaker_turns[-1].ended_at = now

        self._current_speaker_id = new_pid
        self._current_speaker_name = self._name_map.get(new_pid)
        self._speaker_since = now
        self._last_speaker_change = now
        self._candidate_speaker_id = None

        # Start new speaker turn
        turn = SpeakerTurn(new_pid, self._current_speaker_name, now)
        self._speaker_turns.append(turn)

    def get_speaker_confidence(self, person_id: int) -> float:
        """Get the current speaking confidence (0-1) for a person."""
        now = time.time()
        return self._compute_speaker_confidence(person_id, now)

    # ── Attention-to-Speaker ───────────────────────────────────────────────

    def get_attention_to_speaker(self, person_id: int) -> float:
        """
        Compute how well person_id is paying attention to the current speaker.
        Returns 0-100 score based on whether their gaze direction points toward
        the speaker's position in frame.
        """
        if self._current_speaker_id is None:
            return 50.0  # No speaker, neutral score

        if person_id == self._current_speaker_id:
            return 100.0  # Speaker is always "attending"

        speaker_pose = self._person_poses.get(self._current_speaker_id)
        person_pose = self._person_poses.get(person_id)

        if not speaker_pose or not person_pose:
            return 50.0

        speaker_cx = speaker_pose["bbox_cx"]
        person_cx = person_pose["bbox_cx"]
        person_yaw = person_pose["yaw"]

        # Determine expected yaw direction to look at speaker
        # If speaker is to the LEFT of person → person should have NEGATIVE yaw (turning left)
        # If speaker is to the RIGHT → person should have POSITIVE yaw
        dx = speaker_cx - person_cx

        if abs(dx) < 50:
            # Speaker is roughly in front, any moderate yaw is fine
            yaw_error = abs(person_yaw)
        else:
            # Expected yaw sign
            expected_sign = 1.0 if dx > 0 else -1.0
            # Person's yaw should match the expected direction
            if (person_yaw * expected_sign) > 0:
                # Looking in the right direction
                yaw_error = max(0, abs(person_yaw) - 5)  # Small bonus
            else:
                # Looking the wrong way
                yaw_error = abs(person_yaw) + abs(dx) * 0.02

        # Convert yaw error to score
        score = max(0, 100 - yaw_error * (100 / ATTENTION_YAW_TOLERANCE))

        # Penalize looking down
        pitch = person_pose.get("pitch", 0)
        if pitch < -20:
            score *= 0.5

        return max(0.0, min(100.0, score))

    def get_all_attention_scores(self) -> dict:
        """Get attention-to-speaker scores for all tracked people."""
        scores = {}
        for pid, name in self._name_map.items():
            scores[pid] = {
                "name": name,
                "score": round(self.get_attention_to_speaker(pid), 1),
                "is_speaker": pid == self._current_speaker_id,
            }
        return scores

    # ── Reaction Tracking ────────────────────────────────────────────────

    def record_reactions_for_utterance(
        self, utterance_text: str, utterance_start: float, utterance_end: float
    ) -> list[Reaction]:
        """
        When an utterance is transcribed, snapshot the engagement/emotion
        of all NON-SPEAKER people and compute deltas.
        Returns list of Reaction objects.
        """
        reactions = []
        now = time.time()

        for pid, history in self._engagement_history.items():
            if pid == self._current_speaker_id:
                continue  # Skip the speaker

            name = self._name_map.get(pid, f"Person {pid}")

            # Current state
            recent = [(t, s, e) for t, s, e in history if t >= utterance_start]
            if not recent:
                continue

            current_score = recent[-1][1]
            current_emotion = recent[-1][2]

            # Score from REACTION_LOOKBACK seconds before utterance
            lookback_cutoff = utterance_start - REACTION_LOOKBACK
            before = [(t, s, e) for t, s, e in history
                      if lookback_cutoff <= t <= utterance_start]
            if before:
                prev_score = sum(s for _, s, _ in before) / len(before)
                prev_emotion = before[0][2]
            else:
                prev_score = current_score
                prev_emotion = current_emotion

            delta = current_score - prev_score

            reaction = Reaction(
                person_id=pid,
                person_name=name,
                engagement_delta=delta,
                emotion_before=prev_emotion,
                emotion_after=current_emotion,
                engagement_score=current_score,
                timestamp=now,
            )
            reactions.append(reaction)
            self._reactions.append(reaction)

            # Auto-flag key moments
            if abs(delta) >= KEY_MOMENT_DELTA_THRESHOLD:
                if delta < 0:
                    desc = (f"{name} disengaged ({delta:+.0f}pts) "
                            f"during this utterance. "
                            f"Emotion: {current_emotion}.")
                else:
                    desc = (f"{name} became more engaged ({delta:+.0f}pts) "
                            f"during this utterance. "
                            f"Emotion: {current_emotion}.")

                moment = KeyMoment(
                    person_id=pid,
                    person_name=name,
                    engagement_delta=delta,
                    emotion=current_emotion,
                    description=desc,
                    utterance_text=utterance_text[:200] if utterance_text else "",
                    timestamp=now,
                )
                self._key_moments.append(moment)

        return reactions

    # ── Public Getters ───────────────────────────────────────────────────

    def get_current_speaker(self) -> Optional[dict]:
        """Get current speaker info or None."""
        if self._current_speaker_id is None:
            return None
        return {
            "person_id": self._current_speaker_id,
            "name": self._current_speaker_name,
            "since": self._speaker_since,
            "duration": time.time() - self._speaker_since,
        }

    def get_speaker_turns(self) -> list[dict]:
        """Get all speaker turns."""
        return [t.to_dict() for t in self._speaker_turns]

    def get_reactions(self, limit: int = 100) -> list[dict]:
        """Get recent reactions."""
        return [r.to_dict() for r in self._reactions[-limit:]]

    def get_key_moments(self, limit: int = 50) -> list[dict]:
        """Get flagged key moments."""
        return [m.to_dict() for m in self._key_moments[-limit:]]

    def get_meeting_data_for_summary(self) -> dict:
        """Get all meeting data for GPT-4o summary generation."""
        # Compute session duration
        start = getattr(self, '_start_time', 0)
        stop = getattr(self, '_stop_time', None) or time.time()
        duration = stop - start if start > 0 else 0

        return {
            "speaker_turns": self.get_speaker_turns(),
            "key_moments": self.get_key_moments(limit=200),
            "reactions": self.get_reactions(limit=500),
            "attention_scores": self.get_all_attention_scores(),
            "session_duration": duration,
            "participant_names": list(self._name_map.values()),
            "participant_count": len(self._name_map),
        }

    def get_meeting_summary_data(self) -> dict:
        """Get everything needed for the full intelligence report.

        Combines meeting data, speaker analysis, and timeline context
        into a single payload for report generation.
        """
        base = self.get_meeting_data_for_summary()

        # Compute per-speaker speaking time
        speaking_time: dict[str, float] = {}
        for turn in self._speaker_turns:
            name = turn.name or "Unknown"
            dur = (turn.ended_at or time.time()) - turn.started_at
            speaking_time[name] = speaking_time.get(name, 0) + dur

        total_speaking = sum(speaking_time.values()) or 1.0
        speaker_analysis = []
        for name, dur in sorted(speaking_time.items(), key=lambda x: -x[1]):
            speaker_analysis.append({
                "name": name,
                "speaking_time_seconds": round(dur, 1),
                "speaking_time_pct": round((dur / total_speaking) * 100, 1),
            })

        base["speaker_analysis"] = speaker_analysis
        base["total_speaker_turns"] = len(self._speaker_turns)
        base["total_reactions"] = len(self._reactions)
        base["total_key_moments"] = len(self._key_moments)

        return base
