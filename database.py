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
                ended_at TEXT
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
        await db.commit()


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


async def start_session(name: str = None) -> int:
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute(
            "INSERT INTO sessions (name, started_at) VALUES (?, ?)",
            (name or f"Session {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}", datetime.utcnow().isoformat())
        )
        await db.commit()
        return cursor.lastrowid


async def stop_session(session_id: int):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("UPDATE sessions SET ended_at=? WHERE id=?", (datetime.utcnow().isoformat(), session_id))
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
