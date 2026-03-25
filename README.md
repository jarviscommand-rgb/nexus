# NEXUS Behavioral Intelligence Platform

Real-time behavioral psychology analysis system using computer vision, facial landmark tracking, and NLP. NEXUS processes live camera feeds to detect faces, recognize individuals, score engagement across eight research-backed signals, perform deep behavioral analysis (stress, deception risk, confidence, agreement), and transcribe speech with sentiment analysis.

Designed for two primary modes: **Classroom** (student engagement tracking) and **Meeting** (speaker detection, attention-to-speaker, reaction tracking, NLP-annotated transcripts, GPT-4o intelligence reports).

---

## Architecture

```
Browser Camera (getUserMedia)
       |
       v
 WebSocket /ws/process  (/ws/process-bin for binary, 33% less bandwidth)
       |
       v
+------+-----------------------------------------------+
|                    main.py (FastAPI)                   |
|  Frame buffer (shared via threading.Lock)              |
|  ThreadPoolExecutor for heavy CV workloads             |
+---+--------+--------+--------+--------+---------+-----+
    |        |        |        |        |         |
    v        v        v        v        v         v
  face_    expr_   engage_  behav_  meeting_  transc_
  engine   engine  engine   engine  engine    engine
    |        |        |        |        |         |
    |        |        |        |        |         v
    |        |        |        |        |     OpenAI Whisper
    |        |        |        |        |         |
    v        v        v        v        v         v
+---+--------+--------+--------+--------+---------+-----+
|              Unified Processing Pipeline               |
|                                                        |
|  face_engine.py        InsightFace buffalo_l           |
|                        106-point facial landmarks      |
|                        Embedding-based recognition     |
|                                                        |
|  expression_engine.py  Landmark-based emotion          |
|                        (happy, neutral, confused,      |
|                         sad, distracted)               |
|                                                        |
|  engagement_engine.py  8-signal composite score        |
|                        Research-backed weights          |
|                                                        |
|  behavioral_engine.py  Deep psychology analysis        |
|                        Discomfort, agreement, stress,  |
|                        skepticism, confidence,         |
|                        deception risk                  |
|                                                        |
|  meeting_engine.py     Speaker detection, attention    |
|                        tracking, reaction capture      |
|                                                        |
|  transcription_engine  Whisper chunked transcription   |
|  nlp_engine.py         Sentiment, keywords, topics    |
|  intelligence_report   GPT-4o report generation        |
+---+---------------------------------------------------+
    |               |                |
    v               v                v
 database.py    /ws/dashboard    /ws/meeting
 (SQLite)       (1 fps updates)  (real-time)
    |               |                |
    v               v                v
 data/          dashboard.html   tactical.html
 attendance.db  (engagement)     (behavioral HUD)
```

### Signal Flow

1. Browser captures camera frames via `getUserMedia` and sends them over WebSocket
2. `face_engine` runs InsightFace detection (every 2 frames) and embedding-based recognition
3. `expression_engine` classifies emotions from facial landmarks (every 8 frames)
4. `engagement_engine` computes 8-signal composite score per person
5. `behavioral_engine` analyzes deep psychological signals from 106-point landmarks
6. In meeting mode, `meeting_engine` tracks speakers and `transcription_engine` pipes audio to Whisper
7. `nlp_engine` analyzes transcript for sentiment, keywords, questions, and topic shifts
8. Annotated frames are sent back to the browser; dashboard WebSockets push summaries at 1 fps

---

## What It Detects

### Engagement Scoring (8 signals)

Each person receives a real-time score from 0-100, computed as a weighted composite of eight behavioral signals derived from published research (Thomas & Jayagopi 2017, Whitehill et al. 2014, Soukupova & Cech 2016, and others). See `SCORING.md` for the full research bibliography and implementation details.

```
Score = 0.20 x Gaze          Eye/head direction toward screen
      + 0.20 x Emotion       Facial expression valence
      + 0.15 x HeadMovement  Nods, shakes, stillness, fidgeting
      + 0.10 x BlinkRate     Alertness via Eye Aspect Ratio
      + 0.10 x Proximity     Lean-in/lean-back via face size delta
      + 0.10 x Presence      Physical visibility in frame
      + 0.10 x Temporal      Score stability over time
      + 0.05 x Mouth         Talking / participation
```

| Range  | Meaning                                    |
|--------|--------------------------------------------|
| 80-100 | Highly engaged -- attentive, positive       |
| 60-79  | Normally engaged -- present and attentive   |
| 40-59  | Partially engaged -- may need attention     |
| 0-39   | Disengaged -- distracted or struggling      |

### Deep Behavioral Psychology

From 106-point facial landmarks, the behavioral engine extracts:

- **Duchenne smile detection** -- genuine vs. performed agreement
- **Deception indicators** -- duping delight, suppressed emotions, blink rate anomalies
- **Discomfort signals** -- lip compression, jaw tension, gaze aversion, freeze response
- **Stress and confidence meters** -- per-person, real-time
- **Power dynamics** -- dominance, deference, validation-seeking
- **Emotional contagion** -- how emotions propagate through the group

### NLP Analysis (Meeting Mode)

- Real-time sentiment analysis per speaker
- Keyword detection (money, risk, disagreement, hedging, power language)
- Question tracking (who asked, was it answered?)
- Verbal vs. behavioral mismatch detection ("says yes, body says no")
- Topic segmentation

### Meeting Intelligence

- Speaker detection and turn tracking
- Utterance-level reaction tracking (who engaged/disengaged when someone spoke)
- GPT-4o intelligence reports with power maps, hidden agenda detection, decision confidence analysis, and persuasion opportunity identification

---

## Setup

### Prerequisites

- Python 3.9 or higher
- OpenSSL (for self-signed certificate generation)
- A webcam or network camera
- OpenAI API key (for Whisper transcription and GPT-4o reports)

### Installation

```bash
# Clone the repository
git clone <repo-url> && cd attendance-app

# Install Python dependencies
pip install -r requirements.txt

# Create environment file
cat > .env << 'EOF'
OPENAI_API_KEY=sk-your-key-here
CAMERA_AUTH_TOKEN=optional-token-for-camera-auth
EOF

# Create required directories (start.sh does this automatically)
mkdir -p data/photos data/face_id_cache
```

Key dependencies: `fastapi`, `uvicorn`, `opencv-python`, `insightface`, `onnxruntime`, `numpy`, `aiosqlite`, `openai`, `nltk`, `scipy`, `fer`, `pydantic`, `python-dotenv`.

### SSL Certificates

NEXUS requires HTTPS because browsers only allow `getUserMedia` (camera access) over secure origins. The startup script auto-generates self-signed certs if none exist:

```bash
# Auto-generated by start.sh, or create manually:
openssl req -x509 -newkey rsa:2048 -keyout key.pem -out cert.pem \
    -days 365 -nodes -subj "/C=US/ST=Local/L=Local/O=NEXUS/CN=localhost"
```

### Running

```bash
# Recommended: use the startup script (handles certs, dirs, port conflicts)
chmod +x start.sh
./start.sh

# Or run directly:
python -m uvicorn main:app \
    --host 0.0.0.0 \
    --port 7788 \
    --ssl-keyfile key.pem \
    --ssl-certfile cert.pem \
    --log-level info
```

The server starts on **https://localhost:7788** by default. Set the `NEXUS_PORT` environment variable to change the port.

On first launch, InsightFace downloads the `buffalo_l` model (~300 MB). This is a one-time operation.

---

## Dashboard URLs

| Path                        | Description                                              |
|-----------------------------|----------------------------------------------------------|
| `/` or `/static/index.html` | Main camera view with live face annotations              |
| `/static/dashboard.html`    | Engagement dashboard -- person cards, timeline, events, heatmap |
| `/static/tactical.html`     | Tactical HUD for meeting-mode behavioral intelligence    |
| `/static/camera-test.html`  | Camera connectivity and WebSocket test page              |

---

## API Reference

### Face Enrollment

| Method | Endpoint          | Description                         |
|--------|-------------------|-------------------------------------|
| POST   | `/enroll`         | Enroll a face (name + photo upload) |
| GET    | `/persons`        | List all enrolled persons           |
| DELETE | `/persons/{id}`   | Remove an enrolled person           |

### Attendance Sessions

| Method | Endpoint              | Description              |
|--------|-----------------------|--------------------------|
| POST   | `/attendance/start`   | Start attendance session |
| POST   | `/attendance/stop`    | Stop session             |
| GET    | `/attendance/current` | Current attendance data  |

### Engagement

| Method | Endpoint           | Description                                         |
|--------|--------------------|-----------------------------------------------------|
| GET    | `/engagement/live` | Live scores with full 8-signal breakdown per person |

### Meeting Mode

| Method | Endpoint              | Description                                              |
|--------|-----------------------|----------------------------------------------------------|
| POST   | `/meeting/start`      | Start meeting mode (enables speaker/NLP tracking)        |
| POST   | `/meeting/stop`       | Stop meeting and generate GPT-4o intelligence report     |
| GET    | `/meeting/status`     | Meeting status with current speaker info                 |
| GET    | `/meeting/transcript` | Full transcript with behavioral annotations              |

### Behavioral Analysis

| Method | Endpoint                      | Description                                              |
|--------|-------------------------------|----------------------------------------------------------|
| GET    | `/api/behavioral/state`       | All person behavioral states (stress, confidence, etc.)  |
| GET    | `/api/behavioral/dynamics`    | Interpersonal dynamics -- gaze matrix, rapport, dominance |
| GET    | `/api/behavioral/insights`    | Real-time behavioral insights                            |

### NLP Analysis

| Method | Endpoint              | Description                    |
|--------|-----------------------|--------------------------------|
| GET    | `/api/nlp/sentiment`  | Sentiment timeline per speaker |
| GET    | `/api/nlp/keywords`   | Keyword alerts                 |
| GET    | `/api/nlp/questions`  | Detected questions             |
| GET    | `/api/nlp/topics`     | Topic segmentation             |
| GET    | `/api/nlp/mismatches` | Verbal-behavioral mismatches   |

### Dashboard Data

| Method | Endpoint                     | Description          |
|--------|------------------------------|----------------------|
| GET    | `/api/dashboard/events`      | Event log            |
| GET    | `/api/dashboard/summaries`   | Per-person summaries |
| GET    | `/api/dashboard/timeline`    | Timeline data        |
| GET    | `/api/dashboard/alerts`      | Active alerts        |
| GET    | `/api/dashboard/heatmap`     | Engagement heatmap   |
| GET    | `/api/dashboard/trends`      | Engagement trends    |

### Debug

| Method | Endpoint            | Description  |
|--------|---------------------|--------------|
| GET    | `/api/debug/status` | System status|
| GET    | `/api/debug/memory` | Memory usage |

### WebSockets

| Endpoint          | Description                                                    |
|-------------------|----------------------------------------------------------------|
| `/ws/process`     | Send camera frames (base64 JSON), receive annotated frames back|
| `/ws/process-bin` | Binary frame protocol (33% less bandwidth than JSON)           |
| `/ws/dashboard`   | Real-time dashboard data stream (1 fps)                        |
| `/ws/meeting`     | Real-time meeting data stream                                  |

---

## Environment Variables

| Variable            | Required | Default | Description                              |
|---------------------|----------|---------|------------------------------------------|
| `OPENAI_API_KEY`    | Yes      | --      | OpenAI API key for Whisper and GPT-4o    |
| `CAMERA_AUTH_TOKEN` | No       | --      | Auth token for camera WebSocket          |
| `NEXUS_PORT`        | No       | 7788    | Server port                              |

---

## File Structure

```
attendance-app/
  main.py                   FastAPI app, WebSocket handlers, frame processing pipeline
  face_engine.py            InsightFace detection, embedding extraction, recognition tracker
  face_identification.py    Background face identification pipeline
  expression_engine.py      Landmark-based emotion classification
  engagement_engine.py      8-signal research-backed engagement scoring
  behavioral_engine.py      Deep psychology analysis from 106-point landmarks
  meeting_engine.py         Speaker detection, attention tracking, reaction capture
  transcription_engine.py   OpenAI Whisper integration (chunked mode for meetings)
  nlp_engine.py             Sentiment, keywords, topics, question detection
  intelligence_report.py    GPT-4o intelligence report generation
  database.py               SQLite database layer (aiosqlite)
  requirements.txt          Python dependencies
  start.sh                  Startup script (auto-certs, port config, conflict resolution)
  install.sh                First-time installation script
  deploy.sh                 Deployment script
  SCORING.md                Full engagement scoring research documentation
  .env                      Environment variables (not committed)
  cert.pem / key.pem        SSL certificates (auto-generated by start.sh)
  data/
    attendance.db            SQLite database
    photos/                  Enrolled face photos
    face_id_cache/           Face identification embedding cache
  static/
    index.html               Main camera view with live annotations
    dashboard.html           Engagement dashboard (cards, timeline, heatmap)
    tactical.html            Tactical behavioral HUD (meeting mode)
    camera-test.html         Camera connectivity test
```

---

## Modes of Operation

### Classroom Mode

Start an attendance session via `/attendance/start`, enroll students via `/enroll`, and open `/static/dashboard.html`. The system continuously tracks each student's engagement score, detects behavioral events (phone use, looking away, confusion, fatigue, fidgeting), and presents everything in the dashboard with per-student cards, sparkline trends, color-coded timelines, and a heatmap.

Detected events include:

| Event          | Trigger                                   | Severity |
|----------------|-------------------------------------------|----------|
| Looking Away   | Gaze score < 30 for 8 seconds            | Warning  |
| Phone Use      | Head pitch < -25 degrees for 5 seconds    | Danger   |
| Confused       | Confused emotion > 60% over 12 seconds    | Warning  |
| Disengaged     | Proximity < 35 and composite < 40         | Warning  |
| Fatigued       | Blink score < 30                          | Info     |
| Fidgeting      | Head movement score < 35                  | Info     |
| Highly Engaged | Composite score > 85                      | Positive |

### Meeting Mode

Start a meeting via `/meeting/start`. This activates:

1. **Speaker detection** -- who is talking, turn duration, interruption tracking
2. **Attention-to-speaker** -- who is watching the current speaker
3. **Reaction capture** -- how participants react to each utterance
4. **Whisper transcription** -- chunked audio transcription via OpenAI
5. **NLP pipeline** -- sentiment, keywords, questions, topic shifts, verbal/nonverbal mismatches
6. **Behavioral analysis** -- stress, confidence, deception risk, agreement, skepticism per person

Open `/static/tactical.html` for the tactical HUD showing interpersonal dynamics, behavioral states, and real-time coaching signals. When you stop the meeting via `/meeting/stop`, GPT-4o generates a comprehensive intelligence report from all collected data.

---

## Performance

- **Face detection**: every 2 frames at 320x320 detection size
- **Emotion classification**: every 8 frames
- **Frame downscaling**: processing at 480px width
- **Computation**: InsightFace and FER run in a ThreadPoolExecutor
- **Caching**: detection results cached between frames
- **WebSocket bandwidth**: JPEG quality 65; binary protocol available for 33% savings
- **Dashboard updates**: separate `/ws/dashboard` at 1 fps (no video overhead)

### Hardware

- **Recommended**: Apple Silicon Mac (M1/M2/M3) for CoreML acceleration
- **Minimum**: Any machine with Python 3.9+ and a camera
- **Memory**: ~500 MB base + ~50 MB per tracked person

---

## License

Proprietary. All rights reserved.
