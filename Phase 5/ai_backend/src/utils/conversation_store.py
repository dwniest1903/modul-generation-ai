from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Optional

DB_PATH = Path(__file__).resolve().parents[2] / "conversations.db"


class ConversationStore:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = str(db_path)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add_turn(
        self,
        session_id: Optional[str],
        user_content: str,
        assistant_content: str,
        endpoint: str = "chat",
    ) -> None:
        if not session_id:
            return
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """
                INSERT INTO session_messages (session_id, endpoint, role, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (session_id, endpoint, "user", user_content, now),
                    (session_id, endpoint, "assistant", assistant_content, now),
                ],
            )
            conn.commit()

    def get_session(self, session_id: str) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, session_id, endpoint, role, content, created_at
                FROM session_messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
            return [dict(r) for r in rows]


conversation_store = ConversationStore()
