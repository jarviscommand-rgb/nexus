# Engagement Scoring Model

## Overview

Each student receives a **real-time engagement score from 0-100**, computed as a weighted composite of four independent signals. Scores update every frame (~10 FPS) and are smoothed on both the backend (rolling windows) and frontend (lerp interpolation) for stable, readable output.

## Composite Score

```
Score = 0.35 × Emotion + 0.30 × Attention + 0.20 × Presence + 0.15 × Responsiveness
```

## Signal Breakdown

### 1. Emotion Score (35% weight)

**What it measures:** How positive the student's facial expressions are.

**How it works:**
- FER (Facial Expression Recognition) classifies the face crop into: happy, sad, confused, distracted, neutral
- Each emotion maps to a score: happy=90, neutral=60, confused=40, sad=20, distracted=15
- The score is the weighted average over a **30-second rolling window**
- More recent and more frequent emotions dominate naturally

**Why 35%:** Facial expression is the most direct, real-time indicator of how a student is receiving content. A student showing happy/neutral expressions is likely engaged; persistent sadness or distraction signals disengagement.

**Limitation:** Some students are naturally less expressive. The other signals compensate.

### 2. Attention Score (30% weight)

**What it measures:** Whether the student is looking at the front of the classroom (camera direction).

**How it works:**
- InsightFace's `buffalo_l` model extracts head pose as [pitch, yaw, roll] in degrees
- Formula: `attention = max(0, 100 - (|yaw| × 2 + |pitch| × 1.5))`
  - Looking straight ahead (yaw≈0, pitch≈0) → score ≈ 100
  - Head turned 30° sideways → score ≈ 40
  - Head turned 45°+ → score ≈ 0
- Averaged over a **10-second rolling window** to smooth natural head movements

**Why 30%:** Gaze direction is the strongest proxy for attention in a classroom. Students looking away consistently are likely not paying attention. The 10-second smoothing prevents penalizing brief glances.

**Design choice:** Yaw (horizontal turn) is weighted 2× more than pitch (vertical tilt) because looking sideways almost always means looking at something else, while looking down could mean reading notes.

### 3. Presence Score (20% weight)

**What it measures:** What fraction of the time the student is physically visible to the camera.

**How it works:**
- Tracks timestamps when the student's face is detected
- Groups detections into 1-second buckets over a **60-second sliding window**
- Score = (buckets with at least one detection / 60) × 100
- A student visible every second scores 100; one visible half the time scores 50

**Why 20%:** Simple but important — you can't be engaged if you're not there. This captures students who step out, fall asleep (face not visible), or are obscured. It's weighted lower because brief absences (looking at a book, leaning over) shouldn't tank the score.

### 4. Responsiveness Score (15% weight)

**What it measures:** Whether the student shows emotional variability (reacting to content) vs. being passive.

**How it works:**
- Counts unique emotions detected in the last **60 seconds**
- Scoring tiers:
  - 1 unique emotion → 30 (passive/zoned out)
  - 2-3 unique emotions → 70 (normal engagement)
  - 4+ unique emotions → 85 (highly reactive)
- **Penalty:** -15 if the dominant emotion is sad or distracted

**Why 15%:** This is the subtlest signal. An engaged student reacts — they smile at a joke, look confused at a hard concept, return to neutral during explanation. A disengaged student stays frozen in one expression. Lower weight because it's noisier and takes longer to stabilize.

## Timing Windows

| Signal | Window | Rationale |
|--------|--------|-----------|
| Emotion | 30 seconds | Short enough to be responsive, long enough to smooth noise |
| Attention | 10 seconds | Head pose changes fast; quick feedback needed |
| Presence | 60 seconds | Longer window for physical presence baseline |
| Responsiveness | 60 seconds | Needs time to observe variability |

## Score Interpretation

| Range | Color | Meaning |
|-------|-------|---------|
| 80-100 | 🟢 Green | Highly engaged — attentive, positive, reactive |
| 60-79 | 🔵 Blue | Normally engaged — present and attentive |
| 40-59 | 🟡 Yellow | Partially engaged — may need attention |
| 0-39 | 🔴 Red | Disengaged — likely distracted, absent, or struggling |

## Alert System

Independent of the engagement score, the system raises **attention alerts** when a student shows confused or sad emotions for more than 10 consecutive seconds. This gives the teacher an immediate signal to check in with that student.

## Data Persistence

- Engagement snapshots are saved to SQLite every 30 seconds during a session
- The CSV export includes average engagement score per student
- Historical engagement data is available per session via the API

## Whisper Transcription

Sessions can optionally record lesson audio via the "Record Lesson" button:
- Audio captured via microphone (sounddevice, 16kHz mono)
- Transcribed using OpenAI Whisper API (whisper-1 model) on session stop
- Transcript + summary saved to the session record
- Non-blocking — recording runs in a background thread

## Technical Notes

- All scoring runs in-process (pure Python, no external services for scoring)
- InsightFace buffalo_l provides face detection, recognition, AND head pose — no additional model needed for attention
- FER provides emotion classification from face crops
- Frontend smooths displayed scores with linear interpolation (lerp) for visual stability
- WebSocket delivers ~10 frames/second with per-face engagement data
