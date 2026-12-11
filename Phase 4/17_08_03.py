import json
from pathlib import Path
import sqlite3
import time
import urllib.request
import numpy as np


def embed_texts(
    texts: list[str],
    model: str = "nomic-embed-text",
    base_url: str = "http://localhost:11434",
) -> list[list[float]]:
    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))["embeddings"]
    except urllib.error.HTTPError as e:
        if e.code == 404 and model != "qwen2.5:1.5b":
            return embed_texts(texts, model="qwen2.5:1.5b", base_url=base_url)
        raise


class SemanticPersistentSession:
    """
    SQLite-backed session store with built-in semantic history search
    using pure Python/NumPy cosine similarity (no external vector DB needed).
    """

    def __init__(self, db_path: str, session_id: str):
        self.db_path = db_path
        self.session_id = session_id
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS semantic_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                timestamp REAL NOT NULL
            )
        """)
        self._conn.commit()

    def add_message(self, role: str, content: str) -> None:
        emb = embed_texts([content])[0]
        self._conn.execute(
            """INSERT INTO semantic_messages
               (session_id, role, content, embedding_json, timestamp)
               VALUES (?, ?, ?, ?, ?)""",
            (self.session_id, role, content, json.dumps(emb), time.time()),
        )
        self._conn.commit()

    def search_history(self, query: str, top_k: int = 3) -> list[dict]:
        """Embed query and rank past messages using cosine similarity in Python."""
        rows = self._conn.execute(
            """SELECT id, role, content, embedding_json, timestamp
               FROM semantic_messages
               WHERE session_id = ?""",
            (self.session_id,),
        ).fetchall()

        if not rows:
            return []

        q_vec = np.array(embed_texts([query])[0], dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return []
        q_vec = q_vec / q_norm

        scored_results = []
        for msg_id, role, content, emb_json, ts in rows:
            doc_vec = np.array(json.loads(emb_json), dtype=np.float32)
            doc_norm = np.linalg.norm(doc_vec)
            if doc_norm == 0:
                continue
            cos_sim = float(np.dot(q_vec, doc_vec / doc_norm))
            scored_results.append(
                {
                    "id": msg_id,
                    "role": role,
                    "content": content,
                    "score": round(cos_sim, 4),
                    "timestamp": ts,
                }
            )

        scored_results.sort(key=lambda x: x["score"], reverse=True)
        return scored_results[:top_k]

    def close(self) -> None:
        self._conn.close()


if __name__ == "__main__":
    print("=" * 68)
    print("EXERCISE 3: SQLITE SEMANTIC SEARCH_HISTORY (PURE PYTHON COSINE)")
    print("=" * 68)

    db_file = "./semantic_history_test.db"
    session = SemanticPersistentSession(db_file, session_id="user_gaby")

    messages = [
        ("user", "We set the API rate limit to 100 requests per minute."),
        ("assistant", "Understood, rate limiting is configured at 100 req/min."),
        ("user", "Let's deploy the frontend on Vercel and backend on Docker."),
        ("assistant", "Vercel + Docker deployment architecture noted."),
        ("user", "Remember to buy coffee beans before Friday."),
        ("assistant", "Added coffee beans to your Friday reminder."),
    ]

    for role, text in messages:
        session.add_message(role, text)

    query = "Where are we hosting the frontend and backend?"
    print(f"\nSearch Query: '{query}'\n")
    matches = session.search_history(query, top_k=2)

    for rank, m in enumerate(matches, start=1):
        print(f"  #{rank} [Cosine Sim: {m['score']:.4f}] ({m['role']}) {m['content']}")

    session.close()
    Path(db_file).unlink(missing_ok=True)