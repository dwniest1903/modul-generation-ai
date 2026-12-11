from dataclasses import dataclass, field
import json
import urllib.request


@dataclass
class Entity:
    name: str
    type: str  # PERSON, ORG, PRODUCT, CONCEPT, PLACE, etc.
    attributes: dict = field(default_factory=dict)

    def update(self, new_attributes: dict) -> None:
        if isinstance(new_attributes, dict):
            self.attributes.update(new_attributes)

    def to_context_string(self) -> str:
        if not self.attributes:
            return f"{self.name} ({self.type})"
        attrs = "; ".join(f"{k}: {v}" for k, v in self.attributes.items())
        return f"{self.name} ({self.type}) - {attrs}"


class EntityMemory:
    """
    Extracts entities from conversation turns and maintains
    a structured fact store using local Ollama. Injects relevant
    entity facts into context before each LLM call.
    """

    def __init__(
        self,
        model: str = "qwen2.5:1.5b",
        base_url: str = "http://localhost:11434",
    ):
        self.model = model
        self.base_url = base_url
        self._entities: dict[str, Entity] = {}

    def _find_existing_key(self, name: str) -> str | None:
        """Cari entitas yang sudah ada (case-insensitive atau partial name match seperti 'Alice' -> 'Alice Chen')."""
        low = name.lower().strip()
        for existing_name in self._entities:
            ex_low = existing_name.lower()
            if low == ex_low or low in ex_low.split() or ex_low in low.split():
                return existing_name
        return None

    def extract_and_update(self, text: str, role: str = "user") -> list[str]:
        """Extract entities from a message and update the store via local Ollama."""
        system_prompt = """Extract named entities and their concrete attributes from the text.
Return ONLY valid JSON matching this schema:
{
  "entities": [
    {"name": "string", "type": "PERSON|ORG|PRODUCT|CONCEPT|PLACE", "attributes": {"key": "value"}}
  ]
}
Only include entities with at least one concrete attribute."""

        payload = json.dumps(
            {
                "model": self.model,
                "format": "json",
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_predict": 256,
                },
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text},
                ],
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
                content = resp_data["message"]["content"]
            data = json.loads(content)
        except (json.JSONDecodeError, KeyError, TypeError):
            return []

        updated = []
        for raw in data.get("entities", []):
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name", "")).strip()
            attrs = raw.get("attributes", {})
            if not name or not isinstance(attrs, dict) or not attrs:
                continue

            existing_key = self._find_existing_key(name)
            if existing_key:
                self._entities[existing_key].update(attrs)
                updated.append(existing_key)
            else:
                self._entities[name] = Entity(
                    name=name,
                    type=str(raw.get("type", "UNKNOWN")).upper(),
                    attributes=attrs,
                )
                updated.append(name)

        return updated

    def get_relevant_context(self, text: str) -> str:
        """Return entity facts for entities mentioned in the text."""
        if not self._entities:
            return ""

        text_low = text.lower()
        mentioned = []
        for name in self._entities:
            name_low = name.lower()
            # Cocokkan nama penuh atau kata pertama dari entitas PERSON (misal 'Alice')
            first_token = name_low.split()[0]
            if name_low in text_low or (
                len(first_token) > 2 and first_token in text_low
            ):
                mentioned.append(name)

        if not mentioned:
            return ""

        lines = ["Known context:"]
        for name in mentioned:
            lines.append(f"  - {self._entities[name].to_context_string()}")
        return "\n".join(lines)

    def get_all_entities(self) -> list[Entity]:
        return list(self._entities.values())


if __name__ == "__main__":
    print("=" * 65)
    print("MODULE 17.4 - ENTITY MEMORY (LOCAL OLLAMA)")
    print("=" * 65)

    em = EntityMemory(model="qwen2.5:1.5b")
    messages = [
        "I'm working with Alice Chen, our ML engineer. She's been building a RAG system using LangChain and ChromaDB.",
        "Alice prefers to use Claude for generation and text-embedding-3-small for embeddings.",
        "Our company, DataFlow AI, is a 12-person startup focused on enterprise RAG solutions.",
    ]

    for msg in messages:
        updated = em.extract_and_update(msg, role="user")
        print(f"Updated entities: {updated}")

    print("\n--- All Stored Entities ---")
    for ent in em.get_all_entities():
        print(f"  * {ent.to_context_string()}")

    query = "What does Alice use for embeddings at DataFlow AI?"
    context = em.get_relevant_context(query)
    print(f"\nQuery: '{query}'")
    print(f"Entity context for query:\n{context}")