from dataclasses import dataclass, field
import json
import time
import urllib.request


@dataclass
class Message:
    role: str  # "user" | "assistant" | "system"
    content: str
    timestamp: float = field(default_factory=time.time)


class SummaryMemory:
    """
    Maintains a sliding window of recent messages plus a compressed
    summary of older context. When the window overflows, the oldest
    turns are summarised and appended to the running summary using local Ollama.
    """

    def __init__(
        self,
        max_recent_turns: int = 6,
        summary_model: str = "qwen2.5:1.5b",
        base_url: str = "http://localhost:11434",
    ):
        self.max_recent = max_recent_turns
        self.summary_model = summary_model
        self.base_url = base_url
        self._recent: list[Message] = []
        self._summary: str = ""

    def add(self, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError(f"role must be 'user' or 'assistant', got {role!r}")

        self._recent.append(Message(role=role, content=content))

        if len(self._recent) > self.max_recent * 2:
            # Compress the oldest half
            to_compress = self._recent[: self.max_recent]
            self._recent = self._recent[self.max_recent :]
            self._summary = self._compress(to_compress)

    def _compress(self, messages: list[Message]) -> str:
        """Summarise a list of messages into a single concise paragraph via Ollama."""
        formatted = "\n".join(
            f"{m.role.upper()}: {m.content}" for m in messages
        )
        prev_block = (
            f"Previous summary:\n{self._summary}\n\n" if self._summary else ""
        )
        new_summary_prompt = (
            "Summarise this conversation segment concisely (2-3 sentences).\n"
            "Preserve key facts, decisions, and user preferences. Omit pleasantries.\n\n"
            f"{prev_block}"
            f"Conversation segment:\n{formatted}"
        )

        payload = json.dumps(
            {
                "model": self.summary_model,
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "num_predict": 180,
                    "stop": ["\n\n\n"],
                },
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a concise conversation summarizer. Output only the summary paragraph.",
                    },
                    {"role": "user", "content": new_summary_prompt},
                ],
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["message"]["content"].strip()

    def get_messages(self, system_prompt: str = "") -> list[dict]:
        """Build API message list with summary prepended to system."""
        result = []
        effective_system = system_prompt
        if self._summary:
            effective_system += (
                f"\n\nConversation summary so far:\n{self._summary}"
            )
        if effective_system:
            result.append(
                {"role": "system", "content": effective_system.strip()}
            )
        result.extend(
            {"role": m.role, "content": m.content} for m in self._recent
        )
        return result

    def stats(self) -> dict:
        return {
            "recent_messages": len(self._recent),
            "summary_chars": len(self._summary),
            "has_summary": bool(self._summary),
        }


if __name__ == "__main__":
    print("=" * 65)
    print("MODULE 17.3 - SUMMARY MEMORY (LOCAL OLLAMA)")
    print("=" * 65)

    # Set max_recent_turns=2 (kapasitas 4 pesan; pesan ke-5 memicu kompresi)
    mem = SummaryMemory(max_recent_turns=2, summary_model="qwen2.5:1.5b")

    conversation = [
        ("user", "Hi, I'm building an offline educational app for 4th graders."),
        ("assistant", "That sounds great! What subject does your app focus on?"),
        ("user", "It teaches Indonesian traditional musical instruments using Python."),
        ("assistant", "Using Python is a solid choice for lightweight offline apps."),
        ("user", "We also added an offline rule-based assistant so it needs zero internet."),
        ("assistant", "A deterministic rule-based assistant ensures fast and reliable responses."),
    ]

    for role, text in conversation:
        mem.add(role, text)

    print("Memory Stats:", mem.stats())
    print("\n--- Generated API Messages (System + Summary + Recent Window) ---")
    for msg in mem.get_messages(system_prompt="You are a helpful software architect."):
        print(f"\n[{msg['role'].upper()}]\n{msg['content']}")