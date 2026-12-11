from dataclasses import dataclass, field
import json
import time
import urllib.request
import uuid
import chromadb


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


@dataclass
class TurnRecord:
    turn_id: str
    user_msg: str
    assistant_msg: str
    timestamp: float = field(default_factory=time.time)


class HybridMemory:
    """
    Combines WindowMemory (recency) and VectorMemory (long-term semantic recall).
    Deduplicates any recalled turns that are already inside the active recent window.
    """

    def __init__(self, max_recent_turns: int = 2, top_k_recall: int = 3):
        self.max_recent_turns = max_recent_turns
        self.top_k_recall = top_k_recall
        self._recent_turns: list[TurnRecord] = []

        self._client = chromadb.EphemeralClient()
        self._collection = self._client.get_or_create_collection(
            name="hybrid_long_term_mem", metadata={"hnsw:space": "cosine"}
        )

    def add_turn(self, user_msg: str, assistant_msg: str) -> None:
        turn_id = f"turn_{uuid.uuid4().hex[:8]}"
        record = TurnRecord(
            turn_id=turn_id, user_msg=user_msg, assistant_msg=assistant_msg
        )

        # 1. Simpan ke WindowMemory (recency)
        self._recent_turns.append(record)
        if len(self._recent_turns) > self.max_recent_turns:
            self._recent_turns = self._recent_turns[-self.max_recent_turns :]

        # 2. Simpan ke VectorMemory (long-term)
        combined = f"User: {user_msg}\nAssistant: {assistant_msg}"
        emb = embed_texts([combined])[0]
        self._collection.add(
            ids=[turn_id],
            documents=[combined],
            embeddings=[emb],
            metadatas=[{"turn_id": turn_id}],
        )

    def build_messages(
        self, current_query: str, system_prompt: str = "You are a helpful assistant."
    ) -> list[dict]:
        recent_ids = {t.turn_id for t in self._recent_turns}
        recalled_blocks: list[str] = []

        # Cari kandidat lebih banyak (max_recent_turns + top_k_recall) agar setelah deduplikasi tetap dapat hingga top_k_recall
        total_stored = self._collection.count()
        if total_stored > 0:
            q_emb = embed_texts([current_query])[0]
            fetch_k = min(total_stored, self.max_recent_turns + self.top_k_recall)
            res = self._collection.query(
                query_embeddings=[q_emb],
                n_results=fetch_k,
                include=["documents", "distances", "metadatas"],
            )

            for doc, dist, meta in zip(
                res["documents"][0], res["distances"][0], res["metadatas"][0]
            ):
                tid = meta.get("turn_id")
                sim = 1 - (dist / 2)
                # Deduplikasi: lewati jika turn_id sudah ada di recent window
                if tid not in recent_ids and sim >= 0.35:
                    recalled_blocks.append(f"[Past Memory | sim={sim:.2f}]\n{doc}")
                    if len(recalled_blocks) >= self.top_k_recall:
                        break

        effective_system = system_prompt
        if recalled_blocks:
            effective_system += (
                "\n\nRelevant past conversation history:\n"
                + "\n---\n".join(recalled_blocks)
            )

        messages = [{"role": "system", "content": effective_system}]
        for turn in self._recent_turns:
            messages.append({"role": "user", "content": turn.user_msg})
            messages.append({"role": "assistant", "content": turn.assistant_msg})
        messages.append({"role": "user", "content": current_query})

        return messages


if __name__ == "__main__":
    print("=" * 68)
    print("EXERCISE 1: HYBRID MEMORY (WINDOW + VECTOR WITH DEDUPLICATION)")
    print("=" * 68)

    hmem = HybridMemory(max_recent_turns=2, top_k_recall=3)

    # Masukkan 5 giliran percakapan (3 giliran awal akan keluar dari window aktif)
    history = [
        ("My database password policy requires 16 characters.", "Noted, 16-character minimum enforced."),
        ("We chose PostgreSQL 16 for the production billing service.", "PostgreSQL 16 is great for ACID billing workloads."),
        ("Our staging server runs on Ubuntu 24.04 LTS.", "Ubuntu 24.04 LTS recorded for staging."),
        ("What is the weather like today?", "It looks sunny and clear outside."),
        ("Can you tell me a quick programming joke?", "Why do programmers prefer dark mode? Because light attracts bugs!"),
    ]

    for u, a in history:
        hmem.add_turn(u, a)

    query = "Which database version did we pick for production billing?"
    built = hmem.build_messages(query)

    print(f"New Query: '{query}'\n")
    for m in built:
        print(f"[{m['role'].upper()}]\n{m['content']}\n" + "-" * 40)