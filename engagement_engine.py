"""
Real-time engagement scoring engine for classroom monitoring.

Computes a 0-100 engagement score per student using four signals:
  - Emotion (35%): weighted average of recent emotions
  - Attention (30%): head pose deviation from forward-facing
  - Presence (20%): detection frequency over sliding window
  - Responsiveness (15%): emotion variability over time
"""

from collections import deque
from typing import Optional


# Emotion weights for scoring
EMOTION_WEIGHTS = {
    "happy": 90,
    "neutral": 60,
    "confused": 40,
    "sad": 20,
    "distracted": 15,
}

# Signal weights in composite score
SIGNAL_WEIGHTS = {
    "emotion": 0.35,
    "attention": 0.30,
    "presence": 0.20,
    "responsiveness": 0.15,
}

# Window durations in seconds
EMOTION_WINDOW = 30
ATTENTION_WINDOW = 10
PRESENCE_WINDOW = 60
RESPONSIVENESS_WINDOW = 60


class _StudentState:
    """Internal per-student rolling state."""

    def __init__(self):
        # (timestamp, emotion_str)
        self.emotions: deque[tuple[float, str]] = deque()
        # (timestamp, attention_score)
        self.attentions: deque[tuple[float, float]] = deque()
        # timestamps of detections
        self.presences: deque[float] = deque()

    def prune(self, now: float):
        """Remove entries outside their respective windows."""
        emotion_cutoff = now - EMOTION_WINDOW
        while self.emotions and self.emotions[0][0] < emotion_cutoff:
            self.emotions.popleft()

        attention_cutoff = now - ATTENTION_WINDOW
        while self.attentions and self.attentions[0][0] < attention_cutoff:
            self.attentions.popleft()

        presence_cutoff = now - PRESENCE_WINDOW
        while self.presences and self.presences[0] < presence_cutoff:
            self.presences.popleft()


class EngagementEngine:
    """Computes real-time engagement scores (0-100) per student."""

    def __init__(self):
        self._students: dict[int, _StudentState] = {}
        self._scores: dict[int, dict[str, float]] = {}

    def _get_state(self, person_id: int) -> _StudentState:
        if person_id not in self._students:
            self._students[person_id] = _StudentState()
        return self._students[person_id]

    # ------------------------------------------------------------------
    # Signal computations
    # ------------------------------------------------------------------

    def _compute_emotion(self, state: _StudentState) -> float:
        """Weighted average of emotions in the 30s window."""
        if not state.emotions:
            return 0.0
        total_weight = 0.0
        total_score = 0.0
        for _, emotion in state.emotions:
            w = 1.0  # each sample counts equally
            total_score += EMOTION_WEIGHTS.get(emotion, 50) * w
            total_weight += w
        return total_score / total_weight

    def _compute_attention(self, state: _StudentState) -> float:
        """Rolling average of pose-based attention over 10s window."""
        if not state.attentions:
            return 0.0
        return sum(s for _, s in state.attentions) / len(state.attentions)

    def _compute_presence(self, state: _StudentState, now: float) -> float:
        """Ratio of 1-second buckets with detections over 60s window."""
        if not state.presences:
            return 0.0
        window_start = now - PRESENCE_WINDOW
        # Bucket each detection into integer-second slots
        buckets: set[int] = set()
        for ts in state.presences:
            buckets.add(int(ts - window_start))
        total_buckets = PRESENCE_WINDOW  # always 60
        return (len(buckets) / total_buckets) * 100

    def _compute_responsiveness(self, state: _StudentState) -> float:
        """Emotion variability in the 60s window (uses full emotion deque + presences window)."""
        # Responsiveness looks at the broader 60s worth of emotions.
        # We use the presence deque timeline but emotion labels from emotions deque.
        # Since emotions deque is only 30s, gather from both emotions and any
        # older records we can infer. For simplicity, we look at all emotions
        # currently stored (up to 30s) plus check presence window context.
        # The spec says 60s window -- we'll keep a separate scan over presences
        # but the emotion labels come from the emotions deque.  In practice the
        # emotions deque is pruned to 30s, so we extend it for responsiveness
        # by also considering the responsiveness needs.  However, the spec says
        # to use a 60s window of emotions -- we'll gather unique emotions from
        # whatever is in the emotions deque (pruned to 30s).
        #
        # To honour the 60s window properly, we actually need to store emotions
        # for 60s. We'll use the presence window as the outer bound and store
        # emotion history longer. Let's adjust: we keep emotions for max(30,60)=60s
        # but score the emotion signal only on the last 30s subset.

        # Gather unique emotions from the full emotions deque (which we'll now
        # keep for 60s, with emotion scoring filtering to 30s internally).
        unique_emotions: set[str] = set()
        for _, emotion in state.emotions:
            unique_emotions.add(emotion)

        count = len(unique_emotions)
        if count <= 1:
            score = 30.0
        elif count <= 3:
            score = 70.0
        else:
            score = 85.0

        # Penalty if dominant emotion is sad or distracted
        if state.emotions:
            freq: dict[str, int] = {}
            for _, e in state.emotions:
                freq[e] = freq.get(e, 0) + 1
            dominant = max(freq, key=freq.get)  # type: ignore[arg-type]
            if dominant in ("sad", "distracted"):
                score = max(0, score - 15)

        return score

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        person_id: int,
        emotion: str,
        head_pose: Optional[list[float]],
        timestamp: float,
    ) -> float:
        """
        Ingest a new observation and return the updated composite score.

        Args:
            person_id: Unique student identifier.
            emotion: Detected emotion label (happy, neutral, confused, sad, distracted).
            head_pose: [pitch, yaw, roll] in degrees from InsightFace, or None.
            timestamp: Unix timestamp of the observation.

        Returns:
            Composite engagement score (0-100).
        """
        state = self._get_state(person_id)

        # Record emotion (keep for 60s to serve responsiveness window)
        state.emotions.append((timestamp, emotion))

        # Record attention from head pose
        if head_pose is not None:
            pitch, yaw, roll = head_pose
            attention = max(0.0, 100.0 - (abs(yaw) * 2 + abs(pitch) * 1.5))
            state.attentions.append((timestamp, attention))

        # Record presence
        state.presences.append(timestamp)

        # Prune old data (emotions pruned to 60s for responsiveness)
        self._prune_all(state, timestamp)

        # Compute all signals
        emotion_score = self._compute_emotion_windowed(state, timestamp)
        attention_score = self._compute_attention(state)
        presence_score = self._compute_presence(state, timestamp)
        responsiveness_score = self._compute_responsiveness(state)

        composite = (
            SIGNAL_WEIGHTS["emotion"] * emotion_score
            + SIGNAL_WEIGHTS["attention"] * attention_score
            + SIGNAL_WEIGHTS["presence"] * presence_score
            + SIGNAL_WEIGHTS["responsiveness"] * responsiveness_score
        )
        composite = max(0.0, min(100.0, composite))

        self._scores[person_id] = {
            "emotion_score": round(emotion_score, 2),
            "attention_score": round(attention_score, 2),
            "presence_score": round(presence_score, 2),
            "responsiveness_score": round(responsiveness_score, 2),
            "composite": round(composite, 2),
        }

        return round(composite, 2)

    def get_score(self, person_id: int) -> float:
        """Return the last computed composite score for a student."""
        if person_id in self._scores:
            return self._scores[person_id]["composite"]
        return 0.0

    def get_all_scores(self) -> dict[int, float]:
        """Return {person_id: composite_score} for all tracked students."""
        return {pid: s["composite"] for pid, s in self._scores.items()}

    def get_class_average(self) -> float:
        """Return the average composite score across all students."""
        if not self._scores:
            return 0.0
        total = sum(s["composite"] for s in self._scores.values())
        return round(total / len(self._scores), 2)

    def get_breakdown(self, person_id: int) -> dict:
        """Return the full score breakdown for a student."""
        if person_id in self._scores:
            return dict(self._scores[person_id])
        return {
            "emotion_score": 0.0,
            "attention_score": 0.0,
            "presence_score": 0.0,
            "responsiveness_score": 0.0,
            "composite": 0.0,
        }

    def reset(self) -> None:
        """Clear all student state and scores."""
        self._students.clear()
        self._scores.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prune_all(self, state: _StudentState, now: float):
        """Prune all deques. Emotions kept for 60s (responsiveness needs it)."""
        # Emotions: keep 60s for responsiveness
        responsiveness_cutoff = now - RESPONSIVENESS_WINDOW
        while state.emotions and state.emotions[0][0] < responsiveness_cutoff:
            state.emotions.popleft()

        # Attention: 10s window
        attention_cutoff = now - ATTENTION_WINDOW
        while state.attentions and state.attentions[0][0] < attention_cutoff:
            state.attentions.popleft()

        # Presence: 60s window
        presence_cutoff = now - PRESENCE_WINDOW
        while state.presences and state.presences[0] < presence_cutoff:
            state.presences.popleft()

    def _compute_emotion_windowed(self, state: _StudentState, now: float) -> float:
        """Emotion score using only the last 30s of emotions."""
        if not state.emotions:
            return 0.0
        cutoff = now - EMOTION_WINDOW
        total_score = 0.0
        count = 0
        for ts, emotion in state.emotions:
            if ts >= cutoff:
                total_score += EMOTION_WEIGHTS.get(emotion, 50)
                count += 1
        if count == 0:
            return 0.0
        return total_score / count
