import json
from pathlib import Path
import sqlite3
import time


class PersistentSession:
    def __init__(self, conn: sqlite3.Connection, user_id: str, max_history: int = 10):
        self._conn = conn
        self.user_id = user_id
        self.max_history = max_history

    def add_message(self, role: str, content: str) -> None:
        self._conn.execute(
            "INSERT INTO user_messages (user_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (self.user_id, role, content, time.time()),
        )
        # Enforces maximum history size per user (delete oldest messages beyond max_history)
        self._conn.execute(
            """
            DELETE FROM user_messages
            WHERE user_id = ?
              AND id NOT IN (
                  SELECT id FROM user_messages
                  WHERE user_id = ?
                  ORDER BY id DESC
                  LIMIT ?
              )
            """,
            (self.user_id, self.user_id, self.max_history),
        )
        self._conn.commit()

    def get_messages(self) -> list[dict]:
        rows = self._conn.execute(
            """SELECT id, role, content, timestamp
               FROM user_messages
               WHERE user_id = ?
               ORDER BY id ASC""",
            (self.user_id,),
        ).fetchall()
        return [
            {"id": r[0], "role": r[1], "content": r[2], "timestamp": r[3]}
            for r in rows
        ]


class MemoryManager:
    """
    Multi-user memory router:
    - Routes requests to the right PersistentSession by user_id
    - Enforces maximum message history per user
    - Exports any user session to structured JSON
    """

    def __init__(self, db_path: str = "./multi_user_memory.db", max_history_per_user: int = 4):
        self.db_path = db_path
        self.max_history_per_user = max_history_per_user
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS user_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp REAL NOT NULL
            )
        """)
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_user_msg ON user_messages (user_id, id)"
        )
        self._conn.commit()

    def get_session(self, user_id: str) -> PersistentSession:
        return PersistentSession(
            conn=self._conn,
            user_id=user_id,
            max_history=self.max_history_per_user,
        )

    def add_message(self, user_id: str, role: str, content: str) -> None:
        session = self.get_session(user_id)
        session.add_message(role, content)

    def export_session(self, user_id: str) -> str:
        session = self.get_session(user_id)
        messages = session.get_messages()
        payload = {
            "user_id": user_id,
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "max_history_limit": self.max_history_per_user,
            "total_stored_messages": len(messages),
            "messages": messages,
        }
        return json.dumps(payload, indent=2)

    def close(self) -> None:
        self._conn.close()


if __name__ == "__main__":
    print("=" * 68)
    print("EXERCISE 4: MULTI-USER MEMORY MANAGER + CAP + JSON EXPORT")
    print("=" * 68)

    db_file = "./multi_user_test.db"
    # Batas maksimal 4 pesan per user
    manager = MemoryManager(db_path=db_file, max_history_per_user=4)

    # User 1 mengirim 6 pesan -> 2 pesan tertua otomatis terhapus
    for i in range(1, 7):
        role = "user" if i % 2 == 1 else "assistant"
        manager.add_message("alice_01", role, f"Alice message #{i}")

    # User 2 mengirim 2 pesan -> terisolasi dari Alice
    manager.add_message("bob_99", "user", "Hello from Bob!")
    manager.add_message("bob_99", "assistant", "Hi Bob, how can I help?")

    print("\n--- Exported JSON for 'alice_01' (Capped at 4 newest messages) ---")
    print(manager.export_session("alice_01"))

    print("\n--- Exported JSON for 'bob_99' ---")
    print(manager.export_session("bob_99"))

    manager.close()
    Path(db_file).unlink(missing_ok=True)