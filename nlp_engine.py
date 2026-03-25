"""
NLP Intelligence Engine for the NEXUS Behavioral Intelligence Platform.

Processes meeting transcripts in real-time to extract:
  - Per-utterance sentiment (VADER)
  - Keyword detection across strategic categories
  - Question detection and answer tracking
  - Lightweight topic segmentation
  - Verbal-behavioral mismatch alerts
  - Real-time intelligence alerts

Designed to receive Utterance objects from transcription_engine.py and
behavioral context from behavioral_engine.py.
"""

import re
import time
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

# ── VADER bootstrap ──────────────────────────────────────────────────────
try:
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
except ImportError:
    SentimentIntensityAnalyzer = None  # type: ignore[misc,assignment]

_vader_instance: Optional[Any] = None


def _get_vader() -> Any:
    """Return a cached VADER analyzer, downloading lexicon on first use."""
    global _vader_instance
    if _vader_instance is not None:
        return _vader_instance

    if SentimentIntensityAnalyzer is None:
        raise ImportError(
            "nltk is required: pip install nltk"
        )

    import nltk  # type: ignore[import-untyped]

    try:
        _vader_instance = SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        _vader_instance = SentimentIntensityAnalyzer()

    return _vader_instance


# ── Keyword categories ───────────────────────────────────────────────────

KEYWORD_CATEGORIES: Dict[str, List[str]] = {
    "money": [
        "cost", "budget", "price", "expensive", "revenue", "profit",
        "margin", "investment", "funding", "pay", "salary", "compensation",
    ],
    "risk": [
        "risk", "concern", "worry", "problem", "issue", "danger",
        "threat", "challenge", "difficult", "uncertain",
    ],
    "disagreement": [
        "disagree", "but", "however", "although", "concern", "not sure",
        "dont think", "wrong", "mistake", "bad idea",
    ],
    "commitment": [
        "promise", "guarantee", "commit", "definitely", "absolutely",
        "will do", "agree", "yes", "sure", "of course",
    ],
    "hedging": [
        "maybe", "perhaps", "possibly", "might", "could be", "not sure",
        "I think", "it depends", "sort of", "kind of",
    ],
    "urgency": [
        "urgent", "asap", "immediately", "deadline", "critical", "must",
        "need to", "right now", "time sensitive",
    ],
    "power": [
        "decide", "approve", "authority", "final say", "my call",
        "I want", "make it happen", "no choice",
    ],
}

# Pre-compile keyword patterns (longest-first so multi-word matches first)
_KEYWORD_PATTERNS: Dict[str, List[Tuple[re.Pattern[str], str]]] = {}
for _cat, _words in KEYWORD_CATEGORIES.items():
    _sorted = sorted(_words, key=len, reverse=True)
    _KEYWORD_PATTERNS[_cat] = [
        (re.compile(r"\b" + re.escape(w) + r"\b", re.IGNORECASE), w)
        for w in _sorted
    ]

# Question detection helpers
_QUESTION_STARTERS = re.compile(
    r"^\s*(who|what|when|where|why|how|do|does|is|are|can|could|would|should)\b",
    re.IGNORECASE,
)

# ── Alert severity levels ────────────────────────────────────────────────
SEVERITY_LOW = "low"
SEVERITY_MEDIUM = "medium"
SEVERITY_HIGH = "high"

# ── Configuration ────────────────────────────────────────────────────────
MAX_HISTORY = 2000          # max utterance records kept
MAX_ALERTS = 500            # max alerts kept
MAX_KEYWORDS = 1000         # max keyword hits kept
SENTIMENT_SHIFT_THRESHOLD = 0.4  # compound score swing to trigger alert
UNANSWERED_TIMEOUT = 60.0   # seconds before flagging unanswered question
HEDGING_SPIKE_WINDOW = 5    # utterances to measure hedging rate
HEDGING_SPIKE_THRESHOLD = 3  # keyword hits in window to trigger alert
TOPIC_MIN_UTTERANCES = 3     # minimum utterances per topic segment
TOPIC_KEYWORD_OVERLAP = 0.3  # max overlap ratio to keep same topic


class NLPEngine:
    """Real-time NLP analysis engine for meeting transcripts."""

    def __init__(self) -> None:
        self._vader = None  # Lazy: loaded on first utterance via _get_vader()

        # ── Per-utterance records ────────────────────────────────────
        self._utterances: deque[Dict[str, Any]] = deque(maxlen=MAX_HISTORY)

        # ── Sentiment tracking ───────────────────────────────────────
        # speaker -> deque of {timestamp, compound, pos, neg, neu}
        self._sentiment_history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=MAX_HISTORY)
        )

        # ── Keyword tracking ─────────────────────────────────────────
        # list of {timestamp, speaker, category, keyword, text}
        self._keyword_hits: deque[Dict[str, Any]] = deque(maxlen=MAX_KEYWORDS)
        # speaker -> category -> count
        self._keyword_freq: Dict[str, Dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        # ── Question tracking ────────────────────────────────────────
        self._questions: deque[Dict[str, Any]] = deque(maxlen=MAX_HISTORY)

        # ── Topic segmentation ───────────────────────────────────────
        self._topic_segments: list[Dict[str, Any]] = []
        self._current_topic_keywords: Dict[str, int] = defaultdict(int)
        self._current_topic_start: Optional[float] = None
        self._current_topic_utterance_count: int = 0

        # ── Mismatch alerts ──────────────────────────────────────────
        self._mismatch_alerts: deque[Dict[str, Any]] = deque(maxlen=MAX_ALERTS)

        # ── General alerts ───────────────────────────────────────────
        self._alerts: deque[Dict[str, Any]] = deque(maxlen=MAX_ALERTS)

    # ═════════════════════════════════════════════════════════════════════
    #  PUBLIC: process an utterance
    # ═════════════════════════════════════════════════════════════════════

    def process_utterance(
        self,
        utterance_text: str,
        speaker_name: str,
        timestamp: float,
        behavioral_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Process a single utterance and return all NLP analysis results.

        Args:
            utterance_text: The transcribed text.
            speaker_name: Name/ID of the speaker.
            timestamp: Unix timestamp of the utterance.
            behavioral_context: Optional dict of concurrent behavioral states
                for all participants, keyed by person name. Each value should
                contain signals like ``head_shaking``, ``lip_compression``,
                ``gaze_aversion``, ``agreement_score``, ``discomfort_score``,
                etc. from the BehavioralEngine.

        Returns:
            Dict with keys: sentiment, keywords, is_question, topic,
            mismatch_alerts, alerts.
        """
        text = utterance_text.strip()
        if not text:
            return self._empty_result(timestamp)

        # 1. Sentiment
        sentiment = self._analyze_sentiment(text, speaker_name, timestamp)

        # 2. Keywords
        keywords = self._detect_keywords(text, speaker_name, timestamp)

        # 3. Question detection
        is_question, question_record = self._detect_question(
            text, speaker_name, timestamp
        )

        # 4. Try to resolve prior unanswered questions
        if not is_question:
            self._try_answer_questions(text, speaker_name, timestamp)

        # 5. Topic tracking
        topic_info = self._update_topics(text, keywords, timestamp)

        # 6. Verbal-behavioral mismatch
        mismatch_alerts: list[Dict[str, Any]] = []
        if behavioral_context:
            mismatch_alerts = self._analyze_verbal_behavioral_mismatch(
                text, sentiment, speaker_name, behavioral_context, timestamp
            )

        # 7. Generate real-time alerts
        new_alerts = self._generate_alerts(
            sentiment, keywords, is_question, speaker_name, timestamp
        )

        # Store utterance record
        record: Dict[str, Any] = {
            "text": text,
            "speaker": speaker_name,
            "timestamp": timestamp,
            "sentiment": sentiment,
            "keywords": keywords,
            "is_question": is_question,
        }
        self._utterances.append(record)

        return {
            "sentiment": sentiment,
            "keywords": keywords,
            "is_question": is_question,
            "question": question_record,
            "topic": topic_info,
            "mismatch_alerts": mismatch_alerts,
            "alerts": new_alerts,
        }

    # ═════════════════════════════════════════════════════════════════════
    #  PUBLIC: query methods
    # ═════════════════════════════════════════════════════════════════════

    def get_sentiment_timeline(
        self, speaker_name: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Get sentiment over time, optionally filtered by speaker."""
        if speaker_name:
            return list(self._sentiment_history.get(speaker_name, []))
        # Merge all speakers, sorted by timestamp
        all_points: list[Dict[str, Any]] = []
        for speaker, history in self._sentiment_history.items():
            for point in history:
                all_points.append({**point, "speaker": speaker})
        all_points.sort(key=lambda p: p["timestamp"])
        return all_points

    def get_keyword_alerts(self, since: float = 0) -> List[Dict[str, Any]]:
        """Get keyword detection alerts since *since* timestamp."""
        return [h for h in self._keyword_hits if h["timestamp"] >= since]

    def get_unanswered_questions(self) -> List[Dict[str, Any]]:
        """Get questions that haven't been answered yet."""
        return [q for q in self._questions if not q["answered"]]

    def get_topic_segments(self) -> List[Dict[str, Any]]:
        """Get meeting topic segments (finalized + current in-progress)."""
        segments = list(self._topic_segments)
        # Append the current in-progress segment if any
        if self._current_topic_start is not None:
            segments.append(self._build_current_topic_segment())
        return segments

    def get_mismatch_alerts(self) -> List[Dict[str, Any]]:
        """Get verbal-behavioral mismatch alerts."""
        return list(self._mismatch_alerts)

    def get_meeting_nlp_summary(self) -> Dict[str, Any]:
        """Get comprehensive NLP summary for the intelligence report."""
        all_sentiments = self.get_sentiment_timeline()
        avg_compound = 0.0
        if all_sentiments:
            avg_compound = sum(s["compound"] for s in all_sentiments) / len(
                all_sentiments
            )

        # Per-speaker sentiment averages
        speaker_sentiment: Dict[str, float] = {}
        for speaker, history in self._sentiment_history.items():
            if history:
                speaker_sentiment[speaker] = sum(
                    s["compound"] for s in history
                ) / len(history)

        # Keyword frequency summary
        keyword_summary: Dict[str, int] = defaultdict(int)
        for hit in self._keyword_hits:
            keyword_summary[hit["category"]] += 1

        unanswered = self.get_unanswered_questions()
        total_questions = len(self._questions)
        answered_count = total_questions - len(unanswered)

        return {
            "total_utterances": len(self._utterances),
            "average_sentiment": round(avg_compound, 3),
            "speaker_sentiment": {
                k: round(v, 3) for k, v in speaker_sentiment.items()
            },
            "keyword_category_counts": dict(keyword_summary),
            "total_questions": total_questions,
            "answered_questions": answered_count,
            "unanswered_questions": [
                {
                    "speaker": q["speaker"],
                    "text": q["text"],
                    "timestamp": q["timestamp"],
                }
                for q in unanswered
            ],
            "topic_segments": self.get_topic_segments(),
            "mismatch_count": len(self._mismatch_alerts),
            "mismatch_alerts": list(self._mismatch_alerts),
            "alert_count": len(self._alerts),
            "speaker_keyword_profile": {
                speaker: dict(cats)
                for speaker, cats in self._keyword_freq.items()
            },
        }

    def reset(self) -> None:
        """Reset all state for a new session."""
        self._utterances.clear()
        self._sentiment_history.clear()
        self._keyword_hits.clear()
        self._keyword_freq.clear()
        self._questions.clear()
        self._topic_segments.clear()
        self._current_topic_keywords.clear()
        self._current_topic_start = None
        self._current_topic_utterance_count = 0
        self._mismatch_alerts.clear()
        self._alerts.clear()

    # ═════════════════════════════════════════════════════════════════════
    #  PRIVATE: sentiment
    # ═════════════════════════════════════════════════════════════════════

    def _analyze_sentiment(
        self, text: str, speaker: str, timestamp: float
    ) -> Dict[str, float]:
        if self._vader is None:
            self._vader = _get_vader()
        scores = self._vader.polarity_scores(text)
        entry = {
            "timestamp": timestamp,
            "positive": scores["pos"],
            "negative": scores["neg"],
            "neutral": scores["neu"],
            "compound": scores["compound"],
        }
        self._sentiment_history[speaker].append(entry)
        return entry

    # ═════════════════════════════════════════════════════════════════════
    #  PRIVATE: keyword detection
    # ═════════════════════════════════════════════════════════════════════

    def _detect_keywords(
        self, text: str, speaker: str, timestamp: float
    ) -> List[Dict[str, Any]]:
        found: list[Dict[str, Any]] = []
        for category, patterns in _KEYWORD_PATTERNS.items():
            for pattern, word in patterns:
                if pattern.search(text):
                    hit = {
                        "timestamp": timestamp,
                        "speaker": speaker,
                        "category": category,
                        "keyword": word,
                        "text": text,
                    }
                    found.append(hit)
                    self._keyword_hits.append(hit)
                    self._keyword_freq[speaker][category] += 1
        return found

    # ═════════════════════════════════════════════════════════════════════
    #  PRIVATE: question detection & tracking
    # ═════════════════════════════════════════════════════════════════════

    def _detect_question(
        self, text: str, speaker: str, timestamp: float
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        is_q = text.rstrip().endswith("?") or bool(_QUESTION_STARTERS.match(text))
        if not is_q:
            return False, None

        # Extract significant words for answer matching
        sig_words = self._significant_words(text)

        record: Dict[str, Any] = {
            "speaker": speaker,
            "text": text,
            "timestamp": timestamp,
            "significant_words": sig_words,
            "answered": False,
            "answered_by": None,
            "answered_at": None,
        }
        self._questions.append(record)
        return True, record

    def _try_answer_questions(
        self, text: str, speaker: str, timestamp: float
    ) -> None:
        """Check if this utterance answers any pending questions."""
        text_words = self._significant_words(text)
        if not text_words:
            return

        for q in self._questions:
            if q["answered"]:
                continue
            # Don't count the same speaker answering their own question
            if q["speaker"] == speaker:
                continue
            # Check word overlap
            overlap = q["significant_words"] & text_words
            if len(overlap) >= max(1, len(q["significant_words"]) // 3):
                q["answered"] = True
                q["answered_by"] = speaker
                q["answered_at"] = timestamp

    @staticmethod
    def _significant_words(text: str) -> set:
        """Extract significant words (lowered, len>=3, no stop words)."""
        _stop = {
            "the", "and", "for", "are", "but", "not", "you", "all",
            "can", "had", "her", "was", "one", "our", "out", "has",
            "have", "this", "that", "with", "from", "they", "been",
            "said", "will", "each", "make", "like", "just", "than",
            "them", "very", "when", "what", "your", "how", "who",
            "where", "why", "does", "would", "could", "should",
            "there", "their", "about", "which", "into", "some",
        }
        words = set(re.findall(r"[a-zA-Z]{3,}", text.lower()))
        return words - _stop

    # ═════════════════════════════════════════════════════════════════════
    #  PRIVATE: topic segmentation
    # ═════════════════════════════════════════════════════════════════════

    def _update_topics(
        self,
        text: str,
        keywords: List[Dict[str, Any]],
        timestamp: float,
    ) -> Dict[str, Any]:
        """Update lightweight topic tracking based on keyword content."""
        # Extract this utterance's content words
        content_words = self._significant_words(text)
        # Include detected keyword categories as topic signals
        for kw in keywords:
            content_words.add(kw["category"])

        if self._current_topic_start is None:
            # Start first topic
            self._current_topic_start = timestamp
            for w in content_words:
                self._current_topic_keywords[w] += 1
            self._current_topic_utterance_count = 1
            return self._build_current_topic_segment()

        # Measure overlap with current topic
        current_keys = set(self._current_topic_keywords.keys())
        if current_keys and content_words:
            overlap = len(content_words & current_keys) / max(
                len(content_words), 1
            )
        else:
            overlap = 0.0

        # If low overlap and enough utterances, start a new topic segment
        if (
            overlap < TOPIC_KEYWORD_OVERLAP
            and self._current_topic_utterance_count >= TOPIC_MIN_UTTERANCES
        ):
            # Finalize current segment
            self._finalize_current_topic(timestamp)
            # Start new segment
            self._current_topic_start = timestamp
            self._current_topic_keywords.clear()
            self._current_topic_utterance_count = 0

        # Accumulate into current topic
        for w in content_words:
            self._current_topic_keywords[w] += 1
        self._current_topic_utterance_count += 1

        return self._build_current_topic_segment()

    def _finalize_current_topic(self, end_time: float) -> None:
        seg = self._build_current_topic_segment()
        seg["end_time"] = end_time
        self._topic_segments.append(seg)

    def _build_current_topic_segment(self) -> Dict[str, Any]:
        # Top keywords by frequency
        sorted_kw = sorted(
            self._current_topic_keywords.items(), key=lambda x: -x[1]
        )
        dominant = [kw for kw, _ in sorted_kw[:8]]
        label = ", ".join(dominant[:4]) if dominant else "general"
        return {
            "start_time": self._current_topic_start,
            "end_time": None,  # still open
            "dominant_keywords": dominant,
            "summary_label": label,
            "utterance_count": self._current_topic_utterance_count,
        }

    # ═════════════════════════════════════════════════════════════════════
    #  PRIVATE: verbal-behavioral mismatch
    # ═════════════════════════════════════════════════════════════════════

    def _analyze_verbal_behavioral_mismatch(
        self,
        text: str,
        sentiment: Dict[str, float],
        speaker: str,
        behavioral_context: Dict[str, Any],
        timestamp: float,
    ) -> List[Dict[str, Any]]:
        """Detect mismatches between verbal signals and behavioral state.

        behavioral_context is keyed by person name. Each value may contain:
            head_shaking (bool), lip_compression (bool), gaze_aversion (bool),
            agreement_score (0-100), discomfort_score (0-100),
            engagement_score (0-100), nodding (bool), etc.
        """
        alerts: list[Dict[str, Any]] = []
        compound = sentiment["compound"]

        # Check listeners (everyone except the speaker)
        for person, state in behavioral_context.items():
            if person == speaker:
                continue

            discomfort = state.get("discomfort_score", 50)
            agreement = state.get("agreement_score", 50)
            head_shaking = state.get("head_shaking", False)
            lip_compression = state.get("lip_compression", False)
            gaze_aversion = state.get("gaze_aversion", False)

            # Verbal positive, listeners showing discomfort
            if compound > 0.3 and discomfort > 65:
                alerts.append(
                    self._mismatch_alert(
                        person=person,
                        verbal_signal=f"speaker positive (compound={compound:.2f})",
                        physical_signal=f"listener discomfort ({discomfort})",
                        mismatch_type="verbal_positive_physical_discomfort",
                        severity=SEVERITY_MEDIUM
                        if discomfort < 80
                        else SEVERITY_HIGH,
                        timestamp=timestamp,
                    )
                )

        # Check the speaker themselves for self-mismatch
        speaker_state = behavioral_context.get(speaker)
        if speaker_state:
            head_shaking = speaker_state.get("head_shaking", False)
            lip_compression = speaker_state.get("lip_compression", False)
            gaze_aversion = speaker_state.get("gaze_aversion", False)

            # "I agree" + head shake
            agreement_words = {"agree", "yes", "sure", "absolutely", "definitely"}
            text_lower = text.lower()
            verbal_agreement = any(w in text_lower for w in agreement_words)

            if verbal_agreement and head_shaking:
                alerts.append(
                    self._mismatch_alert(
                        person=speaker,
                        verbal_signal="verbal agreement",
                        physical_signal="head shaking (disagreement)",
                        mismatch_type="verbal_agreement_physical_disagreement",
                        severity=SEVERITY_HIGH,
                        timestamp=timestamp,
                    )
                )

            if verbal_agreement and lip_compression:
                alerts.append(
                    self._mismatch_alert(
                        person=speaker,
                        verbal_signal="verbal agreement",
                        physical_signal="lip compression (suppressed objection)",
                        mismatch_type="verbal_agreement_physical_suppression",
                        severity=SEVERITY_MEDIUM,
                        timestamp=timestamp,
                    )
                )

            if verbal_agreement and gaze_aversion:
                alerts.append(
                    self._mismatch_alert(
                        person=speaker,
                        verbal_signal="verbal agreement",
                        physical_signal="gaze aversion (avoidance)",
                        mismatch_type="verbal_agreement_gaze_aversion",
                        severity=SEVERITY_MEDIUM,
                        timestamp=timestamp,
                    )
                )

            # Positive sentiment + high discomfort score on speaker
            speaker_discomfort = speaker_state.get("discomfort_score", 50)
            if compound > 0.3 and speaker_discomfort > 70:
                alerts.append(
                    self._mismatch_alert(
                        person=speaker,
                        verbal_signal=f"positive speech (compound={compound:.2f})",
                        physical_signal=f"self discomfort ({speaker_discomfort})",
                        mismatch_type="verbal_positive_self_discomfort",
                        severity=SEVERITY_HIGH,
                        timestamp=timestamp,
                    )
                )

        return alerts

    def _mismatch_alert(
        self,
        person: str,
        verbal_signal: str,
        physical_signal: str,
        mismatch_type: str,
        severity: str,
        timestamp: float,
    ) -> Dict[str, Any]:
        alert = {
            "person": person,
            "verbal_signal": verbal_signal,
            "physical_signal": physical_signal,
            "mismatch_type": mismatch_type,
            "severity": severity,
            "timestamp": timestamp,
        }
        self._mismatch_alerts.append(alert)
        return alert

    # ═════════════════════════════════════════════════════════════════════
    #  PRIVATE: real-time alert generation
    # ═════════════════════════════════════════════════════════════════════

    def _generate_alerts(
        self,
        sentiment: Dict[str, float],
        keywords: List[Dict[str, Any]],
        is_question: bool,
        speaker: str,
        timestamp: float,
    ) -> List[Dict[str, Any]]:
        alerts: list[Dict[str, Any]] = []

        # ── Sensitive topic (money/risk keyword spike) ───────────────
        sensitive_cats = {"money", "risk"}
        sensitive_hits = [k for k in keywords if k["category"] in sensitive_cats]
        if len(sensitive_hits) >= 2:
            alerts.append(
                self._new_alert(
                    "sensitive_topic",
                    f"Multiple money/risk keywords from {speaker}",
                    SEVERITY_MEDIUM,
                    timestamp,
                    speaker=speaker,
                )
            )

        # ── Sharp sentiment drop ─────────────────────────────────────
        history = self._sentiment_history.get(speaker)
        if history and len(history) >= 2:
            prev = history[-2]["compound"]
            curr = sentiment["compound"]
            if prev - curr >= SENTIMENT_SHIFT_THRESHOLD:
                alerts.append(
                    self._new_alert(
                        "sentiment_drop",
                        f"{speaker} sentiment dropped {prev:.2f} → {curr:.2f}",
                        SEVERITY_HIGH if (prev - curr) >= 0.6 else SEVERITY_MEDIUM,
                        timestamp,
                        speaker=speaker,
                    )
                )

        # ── Hedging spike ────────────────────────────────────────────
        recent_hedging = sum(
            1
            for h in self._keyword_hits
            if h["category"] == "hedging"
            and h["speaker"] == speaker
            and h["timestamp"] >= timestamp - 120  # last 2 minutes
        )
        # Count recent utterances from this speaker in the same window
        recent_utterance_count = sum(
            1
            for u in self._utterances
            if u["speaker"] == speaker
            and u["timestamp"] >= timestamp - 120
        )
        if (
            recent_hedging >= HEDGING_SPIKE_THRESHOLD
            and recent_utterance_count <= HEDGING_SPIKE_WINDOW
        ):
            alerts.append(
                self._new_alert(
                    "hedging_increase",
                    f"{speaker} hedging language increasing ({recent_hedging} hits)",
                    SEVERITY_MEDIUM,
                    timestamp,
                    speaker=speaker,
                )
            )

        # ── Power language ───────────────────────────────────────────
        power_hits = [k for k in keywords if k["category"] == "power"]
        if power_hits:
            alerts.append(
                self._new_alert(
                    "power_language",
                    f"{speaker} used power/dominance language",
                    SEVERITY_LOW,
                    timestamp,
                    speaker=speaker,
                )
            )

        # ── Unanswered questions (check all pending) ─────────────────
        for q in self._questions:
            if (
                not q["answered"]
                and timestamp - q["timestamp"] > UNANSWERED_TIMEOUT
            ):
                # Only alert once per question (mark with flag)
                if not q.get("_timeout_alerted"):
                    q["_timeout_alerted"] = True
                    alerts.append(
                        self._new_alert(
                            "unanswered_question",
                            f"Question from {q['speaker']} unanswered for "
                            f"{timestamp - q['timestamp']:.0f}s: "
                            f"{q['text'][:80]}",
                            SEVERITY_MEDIUM,
                            timestamp,
                            speaker=q["speaker"],
                        )
                    )

        return alerts

    def _new_alert(
        self,
        alert_type: str,
        message: str,
        severity: str,
        timestamp: float,
        speaker: Optional[str] = None,
    ) -> Dict[str, Any]:
        alert = {
            "type": alert_type,
            "message": message,
            "severity": severity,
            "timestamp": timestamp,
            "speaker": speaker,
        }
        self._alerts.append(alert)
        return alert

    # ═════════════════════════════════════════════════════════════════════
    #  PRIVATE: helpers
    # ═════════════════════════════════════════════════════════════════════

    @staticmethod
    def _empty_result(timestamp: float) -> Dict[str, Any]:
        return {
            "sentiment": {
                "timestamp": timestamp,
                "positive": 0.0,
                "negative": 0.0,
                "neutral": 1.0,
                "compound": 0.0,
            },
            "keywords": [],
            "is_question": False,
            "question": None,
            "topic": None,
            "mismatch_alerts": [],
            "alerts": [],
        }
