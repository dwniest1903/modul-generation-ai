class SessionMemoryService:
    def __init__(self, max_turns: int = 10):
        self._store: dict[str, list[dict]] = {}
        self.max_turns = max_turns

    def get_history(self, session_id: str) -> list[dict]:
        return list(self._store.get(session_id, []))

    def append(self, session_id: str, role: str, content: str) -> None:
        history = self._store.setdefault(session_id, [])
        history.append({"role": role, "content": content})
        if len(history) > self.max_turns * 2:
            self._store[session_id] = history[-(self.max_turns * 2):]

memory_service = SessionMemoryService()
