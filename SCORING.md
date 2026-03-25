# Engagement Scoring Model v2 — Research-Backed

## Overview

Each student receives a **real-time engagement score from 0-100**, computed as a weighted composite of **eight independent behavioral signals** derived from academic research on classroom engagement detection. Scores update at ~15 FPS and are smoothed on both backend (rolling windows) and frontend (lerp interpolation).

## Research Foundation

This scoring model is based on findings from:

1. **Thomas & Jayagopi (2017)** — "Predicting student engagement in classrooms using facial behavioral cues" (ACM SIGCHI MIE Workshop)
   - Key finding: Head pose and eye gaze are the strongest predictors of engagement
   - Used: Gaze direction signal (20% weight)

2. **Whitehill et al. (2014)** — "The Faces of Engagement: Automatic Recognition of Student Engagement from Facial Expressions" (IEEE Trans. Affective Computing)
   - Key finding: Facial expression alone achieves ~70% accuracy; combined with gaze/pose reaches ~83%
   - Used: Emotion valence signal (20% weight)

3. **PMC 2022** — "Assessing student engagement from facial behavior in on-line learning"
   - Key finding: Action Units + head pose + eye gaze features using OpenFace 2.0; behavioral synchrony matters
   - Used: Temporal stability signal, head movement patterns

4. **Soukupova & Cech (2016)** — "Real-Time Eye Blink Detection using Facial Landmarks"
   - Key finding: Eye Aspect Ratio (EAR) reliably detects blinks from 6 periocular landmarks
   - Used: Blink rate signal (10% weight)

5. **MDPI 2025** — "Classroom Behavior Recognition Using Computer Vision: A Systematic Review"
   - Key finding: Body posture (leaning forward/back) is a strong engagement predictor; face size change proxies posture
   - Used: Face proximity signal (10% weight)

6. **Chen (2015)** — "Head Nod Detection from a Full 3D Model" (ICCV Workshop)
   - Key finding: Nodding detected from pitch oscillation, duration ~850ms; shaking from yaw oscillation
   - Used: Head movement signal (15% weight)

7. **ScienceDirect 2023** — "Engagement detection for STEM education through computer vision"
   - Key finding: Combining facial emotions, pose estimation, and head rotation provides robust real-time engagement estimation
   - Used: Multi-signal fusion approach

## Composite Score Formula

```
Score = 0.20 × Gaze + 0.15 × HeadMovement + 0.10 × BlinkRate + 0.10 × Proximity
      + 0.05 × Mouth + 0.20 × Emotion + 0.10 × Presence + 0.10 × Temporal
```

## Signal Breakdown

### 1. Gaze Direction (20% weight) — STRONGEST PREDICTOR

**What it measures:** Whether the student is looking at the board/screen vs. away or down.

**How it works:**
- InsightFace provides head pose as [pitch, yaw, roll] in degrees
- Yaw penalty: `|yaw| × 3.0` (capped at 80) — looking sideways
- Pitch handling:
  - Mild downward (0° to -15°): minimal penalty (reading notes is OK)
  - Strong downward (-25° to -60°): heavy penalty (phone use)
  - Upward: moderate penalty
- Score = `max(0, 100 - yaw_penalty - pitch_penalty)`
- **10-second rolling window** for smoothing

**Research basis:** Thomas & Jayagopi 2017 found gaze direction is the single strongest predictor of engagement, outperforming facial expression alone. Yaw weighted more heavily because horizontal looking almost always means off-task.

### 2. Head Movement Patterns (15% weight)

**What it measures:** Whether the student nods (comprehension), shakes head (confusion), stays still (focused), or fidgets (distracted).

**How it works:**
- Computes pitch and yaw deltas over **5-second window**
- Nod detection: pitch oscillation > 2°/frame with stable yaw → Score: 85 (comprehension)
- Shake detection: yaw oscillation > 3°/frame with stable pitch → Score: 40 (confusion)
- Still (< 1.5° total movement) → Score: 75 (focused)
- Normal movement (1.5-5°) → Score: 60
- Excessive movement (> 5°) → Score: 30 (fidgeting)

**Research basis:** Chen 2015 demonstrated head nod detection from pitch angles. Average nod duration is ~850ms. Nodding correlates with comprehension/agreement in educational settings.

### 3. Blink Rate (10% weight)

**What it measures:** Alertness and fatigue level from spontaneous blink frequency.

**How it works:**
- Eye Aspect Ratio (EAR) computed from 6 periocular landmarks per eye
- `EAR = (||p2-p6|| + ||p3-p5||) / (2 × ||p1-p4||)`
- Blink detected when EAR drops below 0.21 threshold for 50-500ms
- Blinks counted over **30-second window**, extrapolated to blinks/minute
- Normal (10-22/min) → 80, Hyperfocused (<10/min) → 70, Elevated (22-30/min) → 50, Fatigued (>30/min) → 25

**Research basis:** Soukupova & Cech 2016. Normal blink rate is 15-20/min. High blink rate correlates with fatigue/drowsiness. Very low rate may indicate staring/hyperfocus.

### 4. Face Proximity (10% weight)

**What it measures:** Leaning forward (engaged) vs. leaning back (disengaged) via face size change.

**How it works:**
- Tracks bounding box area over **20-second window**
- Establishes baseline from first 30 detections (exponential moving average)
- Current/baseline ratio:
  - > 1.15: leaning significantly forward → 90
  - > 1.05: slightly forward → 75
  - 0.92 - 1.05: normal position → 60
  - 0.80 - 0.92: leaning back → 40
  - < 0.80: very far → 20

**Research basis:** MDPI 2025 systematic review identifies posture as a key engagement indicator. Face size change is a reliable proxy when full-body pose estimation is unavailable.

### 5. Mouth State (5% weight)

**What it measures:** Talking/asking questions (engaged) vs. surprise/confusion (open mouth).

**How it works:**
- Mouth Aspect Ratio computed from lip landmarks (vertical/horizontal distance)
- Open frames ratio over 10-second window:
  - > 50% open: talking/participating → 75
  - 20-50% open: some participation → 65
  - High ratio (> 0.5): surprise/confusion → 55
  - Closed: neutral → 60

**Research basis:** Facial behavior research shows mouth state correlates with verbal participation and emotional reactions (surprise, confusion).

### 6. Emotion Valence (20% weight)

**What it measures:** How positive/engaged the student's facial expressions are.

**How it works:**
- FER classifies face crop into: happy, sad, confused, distracted, neutral
- Each emotion maps to a score: happy=90, neutral=60, confused=40, sad=20, distracted=15
- **30-second rolling window** average

**Research basis:** Whitehill et al. 2014 showed facial expression alone achieves ~70% engagement prediction accuracy. Combined with other signals, it provides a reliable valence indicator.

### 7. Presence (10% weight)

**What it measures:** Physical visibility — whether the student is in the camera frame.

**How it works:**
- Groups detections into 1-second buckets over **60-second window**
- Score = (buckets with detections / 60) × 100

**Research basis:** Simple but essential — engagement requires physical presence. Captures absences, sleeping (face not visible), or obstruction.

### 8. Temporal Stability (10% weight)

**What it measures:** Sustained engagement vs. fluctuating attention.

**How it works:**
- Tracks composite score history over **30-second window**
- Low variance + high average → 85 (sustained attention)
- Low variance + low average → 50 (sustained disengagement)
- Improving trend (second half > first half by >10) → 75
- Declining trend → 35
- Normal fluctuation → 60

**Research basis:** PMC 2022 found that temporal patterns of attention (sustained vs. fluctuating) are important predictors beyond instantaneous measurements.

## Event Detection System

The engine detects notable behavioral events for teacher awareness:

| Event | Trigger | Icon | Severity | Cooldown |
|-------|---------|------|----------|----------|
| Looking Away | Gaze score < 30 + avg yaw > 25° for 8s | ⚠️ | Warning | 15s |
| Phone Use | Avg pitch < -25° for 5s | 📵 | Danger | 15s |
| Confused | Confused emotion > 60% of last 12s | 😕 | Warning | 15s |
| Disengaged | Proximity < 35 + composite < 40 | 😴 | Warning | 15s |
| Fatigued | Blink score < 30 | 😴 | Info | 15s |
| Fidgeting | Head movement score < 35 | 🔄 | Info | 15s |
| Highly Engaged | Composite > 85 | 🌟 | Positive | 15s |

## Score Interpretation

| Range | Color | Meaning |
|-------|-------|---------|
| 80-100 | 🟢 Green | Highly engaged — attentive, positive, reactive |
| 60-79 | 🔵 Blue | Normally engaged — present and attentive |
| 40-59 | 🟡 Yellow | Partially engaged — may need attention |
| 0-39 | 🔴 Red | Disengaged — likely distracted, absent, or struggling |

## Performance Optimizations

- **Frame skipping**: Face detection runs every 2 frames, emotion every 8 frames
- **Downscaling**: Processing frames downscaled to 480px width (vs 640px)
- **Thread pool**: Heavy computation (InsightFace, FER) runs in a ThreadPoolExecutor
- **Cached detections**: Results cached between detection frames
- **Lower JPEG quality**: WebSocket frames at quality 65 (vs 75) for bandwidth
- **Separate WebSocket**: Dashboard has its own `/ws/dashboard` with 1s updates (no video)

## Dashboard

Live dashboard at `/dashboard` with:
- **Event Log**: Timestamped, filterable log of all notable events
- **Person Cards**: Per-student summary with sparkline trends, warning counts, time-on-task
- **Timeline View**: Color-coded horizontal timeline per student with hover tooltips
- **Alerts Panel**: Currently active alerts sorted by urgency

## Technical Architecture

```
Camera (30fps capture)
  ↓
Frame Buffer (shared via lock)
  ↓
WebSocket Handler (15fps to HUD client)
  ↓
ThreadPoolExecutor (2 workers)
  ├── Face Detection (every 2 frames, 320×320 det_size, CoreML/CPU)
  ├── Face Matching (cosine similarity against enrolled embeddings)
  └── Emotion Classification (every 8 frames, FER on face crop)
  ↓
Engagement Engine (all 8 signals computed in-process)
  ├── Gaze Direction (from head pose yaw/pitch)
  ├── Head Movement (from pose deltas)
  ├── Blink Rate (from EAR landmarks)
  ├── Face Proximity (from bbox area change)
  ├── Mouth State (from lip landmarks)
  ├── Emotion Valence (from FER classification)
  ├── Presence (from detection timestamps)
  └── Temporal Stability (from score history)
  ↓
Dashboard WebSocket (1fps, events + summaries + timelines)
  ↓
HUD WebSocket (15fps, frame + face data + scores)
```
