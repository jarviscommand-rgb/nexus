import aiosqlite
import numpy as np
import pickle
from pathlib import Path
from datetime import datetime

DB_PATH = Path("data/attendance.db")


async def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS persons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                photo_path TEXT,
                embedding BLOB NOT NULL,
                enrolled_at TEXT NOT NULL
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                transcript TEXT,
                summary TEXT,
                mode TEXT DEFAULT 'classroom'
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS attendance_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                person_id INTEGER,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id),
                FOREIGN KEY (person_id) REFERENCES persons(id)
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS engagement_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                person_id INTEGER,
                timestamp TEXT NOT NULL,
                composite_score REAL,
                emotion_score REAL,
                attention_score REAL,
                presence_score REAL,
                responsiveness_score REAL,
                FOREIGN KEY (session_id) REFERENCES sessions(id),
                FOREIGN KEY (person_id) REFERENCES persons(id)
            )
        """)
        # ── Meeting Mode Tables ──────────────────────────────────────
        await db.execute("""
            CREATE TABLE IF NOT EXISTS utterances (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                speaker_name TEXT,
                speaker_id INTEGER,
                text TEXT,
                started_at TEXT NOT NULL,
                ended_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS reactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                utterance_id INTEGER,
                person_id INTEGER,
                person_name TEXT,
                engagement_delta REAL,
                emotion_before TEXT,
                emotion_after TEXT,
                engagement_score REAL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (utterance_id) REFERENCES utterances(id)
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS key_moments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                utterance_id INTEGER,
                person_id INTEGER,
                person_name TEXT,
                engagement_delta REAL,
                emotion TEXT,
                description TEXT,
                utterance_text TEXT,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            )
        """)
        # Migration: add new columns to existing tables
        for col in ("transcript TEXT", "summary TEXT", "mode TEXT DEFAULT 'classroom'",
                     "intelligence_report TEXT"):
            try:
                await db.execute(f"ALTER TABLE sessions ADD COLUMN {col}")
            except Exception:
                pass  # column already exists
        # Utterances migration
        for col in ("behavioral_annotations TEXT",):
            try:
                await db.execute(f"ALTER TABLE utterances ADD COLUMN {col}")
            except Exception:
                pass  # column already exists
        await db.commit()


# ── Persons ──────────────────────────────────────────────────────────────────

async def add_person(name: str, photo_path: str, embedding: np.ndarray) -> int:
    blob = pickle.dumps(embedding)
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute(
            "INSERT INTO persons (name, photo_path, embedding, enrolled_at) VALUES (?, ?, ?, ?)",
            (name, photo_path, blob, datetime.utcnow().isoformat())
        )
        await db.commit()
        return cursor.lastrowid


async def get_all_persons():
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute("SELECT id, name, photo_path, enrolled_at FROM persons")
        return [dict(row) for row in await cursor.fetchall()]


async def get_persons_with_embeddings():
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute("SELECT id, name, embedding FROM persons")
        rows = await cursor.fetchall()
        return [(row["id"], row["name"], pickle.loads(row["embedding"])) for row in rows]


async def delete_person(person_id: int):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("DELETE FROM persons WHERE id=?", (person_id,))
        await db.commit()


# ── Sessions ─────────────────────────────────────────────────────────────────

async def start_session(name: str = None, mode: str = "classroom") -> int:
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute(
            "INSERT INTO sessions (name, started_at, mode) VALUES (?, ?, ?)",
            (name or f"Session {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}",
             datetime.utcnow().isoformat(), mode)
        )
        await db.commit()
        return cursor.lastrowid


async def stop_session(session_id: int):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("UPDATE sessions SET ended_at=? WHERE id=?",
                         (datetime.utcnow().isoformat(), session_id))
        await db.commit()


async def update_session_mode(session_id: int, mode: str):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("UPDATE sessions SET mode=? WHERE id=?", (mode, session_id))
        await db.commit()


async def upsert_attendance(session_id: int, person_id: int):
    now = datetime.utcnow().isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute(
            "SELECT id FROM attendance_records WHERE session_id=? AND person_id=?",
            (session_id, person_id)
        )
        row = await cursor.fetchone()
        if row:
            await db.execute("UPDATE attendance_records SET last_seen=? WHERE id=?", (now, row[0]))
        else:
            await db.execute(
                "INSERT INTO attendance_records (session_id, person_id, first_seen, last_seen) VALUES (?,?,?,?)",
                (session_id, person_id, now, now)
            )
        await db.commit()


async def get_session_attendance(session_id: int):
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute("""
            SELECT p.name, ar.first_seen, ar.last_seen
            FROM attendance_records ar
            JOIN persons p ON p.id = ar.person_id
            WHERE ar.session_id = ?
        """, (session_id,))
        return [dict(row) for row in await cursor.fetchall()]


async def get_all_sessions():
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute("SELECT * FROM sessions ORDER BY started_at DESC")
        return [dict(row) for row in await cursor.fetchall()]


async def save_transcript(session_id: int, transcript: str, summary: str):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "UPDATE sessions SET transcript=?, summary=? WHERE id=?",
            (transcript, summary, session_id),
        )
        await db.commit()


async def get_session_transcript(session_id: int) -> dict:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT transcript, summary, intelligence_report FROM sessions WHERE id=?", (session_id,)
        )
        row = await cursor.fetchone()
        if row:
            report_raw = row["intelligence_report"]
            report = None
            if report_raw:
                import json as _json
                try:
                    report = _json.loads(report_raw)
                except (ValueError, TypeError):
                    report = report_raw
            return {"transcript": row["transcript"], "summary": row["summary"],
                    "intelligence_report": report}
        return {"transcript": None, "summary": None, "intelligence_report": None}


async def save_intelligence_report(session_id: int, report: dict):
    """Save the intelligence report JSON to the session."""
    import json as _json
    report_json = _json.dumps(report)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "UPDATE sessions SET intelligence_report=? WHERE id=?",
            (report_json, session_id),
        )
        await db.commit()


# ── Engagement Snapshots ─────────────────────────────────────────────────────

async def save_engagement_snapshot(session_id: int, person_id: int, scores: dict):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """INSERT INTO engagement_snapshots
               (session_id, person_id, timestamp, composite_score, emotion_score,
                attention_score, presence_score, responsiveness_score)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id,
                person_id,
                datetime.utcnow().isoformat(),
                scores.get("composite", 0),
                scores.get("emotion_score", 0),
                scores.get("attention_score", 0),
                scores.get("presence_score", 0),
                scores.get("responsiveness_score", 0),
            ),
        )
        await db.commit()


async def get_session_engagement(session_id: int) -> list:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            """SELECT es.*, p.name
               FROM engagement_snapshots es
               JOIN persons p ON p.id = es.person_id
               WHERE es.session_id = ?
               ORDER BY es.timestamp""",
            (session_id,),
        )
        return [dict(row) for row in await cursor.fetchall()]


# ── Meeting Mode: Utterances ─────────────────────────────────────────────────

async def save_utterance(session_id: int, speaker_name: str, speaker_id: int,
                         text: str, started_at: float, ended_at: float,
                         behavioral_annotations: str = None) -> int:
    """Save an utterance and return its ID."""
    from datetime import datetime as dt
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute(
            """INSERT INTO utterances (session_id, speaker_name, speaker_id, text,
               started_at, ended_at, behavioral_annotations)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (session_id, speaker_name, speaker_id, text,
             dt.utcfromtimestamp(started_at).isoformat(),
             dt.utcfromtimestamp(ended_at).isoformat(),
             behavioral_annotations),
        )
        await db.commit()
        return cursor.lastrowid


async def save_reaction(utterance_id: int, person_id: int, person_name: str,
                        engagement_delta: float, emotion_before: str,
                        emotion_after: str, engagement_score: float):
    """Save a reaction to an utterance."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """INSERT INTO reactions
               (utterance_id, person_id, person_name, engagement_delta,
                emotion_before, emotion_after, engagement_score, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (utterance_id, person_id, person_name, engagement_delta,
             emotion_before, emotion_after, engagement_score,
             datetime.utcnow().isoformat()),
        )
        await db.commit()


async def save_key_moment(session_id: int, utterance_id: int, person_id: int,
                          person_name: str, engagement_delta: float,
                          emotion: str, description: str, utterance_text: str):
    """Save a key moment."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """INSERT INTO key_moments
               (session_id, utterance_id, person_id, person_name,
                engagement_delta, emotion, description, utterance_text, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (session_id, utterance_id, person_id, person_name,
             engagement_delta, emotion, description, utterance_text,
             datetime.utcnow().isoformat()),
        )
        await db.commit()


async def get_session_utterances(session_id: int) -> list:
    """Get all utterances for a session."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT * FROM utterances WHERE session_id=? ORDER BY started_at",
            (session_id,),
        )
        return [dict(row) for row in await cursor.fetchall()]


async def get_utterance_reactions(utterance_id: int) -> list:
    """Get reactions for a specific utterance."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT * FROM reactions WHERE utterance_id=? ORDER BY timestamp",
            (utterance_id,),
        )
        return [dict(row) for row in await cursor.fetchall()]


async def get_session_key_moments(session_id: int) -> list:
    """Get all key moments for a session."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT * FROM key_moments WHERE session_id=? ORDER BY timestamp",
            (session_id,),
        )
        return [dict(row) for row in await cursor.fetchall()]


async def get_session_reactions(session_id: int) -> list:
    """Get all reactions for a session (joined with utterances)."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            """SELECT r.*, u.text as utterance_text, u.speaker_name as utterance_speaker
               FROM reactions r
               JOIN utterances u ON u.id = r.utterance_id
               WHERE u.session_id = ?
               ORDER BY r.timestamp""",
            (session_id,),
        )
        return [dict(row) for row in await cursor.fetchall()]
