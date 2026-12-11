from dataclasses import dataclass, field
import json
import urllib.request


def ollama_chat(
    messages: list[dict],
    model: str = "qwen2.5:1.5b",
    temperature: float = 0.2,
    max_tokens: int = 220,
    json_mode: bool = False,
) -> str:
    body: dict = {
        "model": model,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
        "messages": messages,
    }
    if json_mode:
        body["format"] = "json"
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))["message"]["content"].strip()


@dataclass
class Entity:
    name: str
    type: str
    attributes: dict = field(default_factory=dict)

    def to_context_string(self) -> str:
        attrs = "; ".join(f"{k}: {v}" for k, v in self.attributes.items())
        return f"{self.name} ({self.type}) -> {attrs}"


class EntityMemory:
    def __init__(self, model: str = "qwen2.5:1.5b"):
        self.model = model
        self._entities: dict[str, Entity] = {}

    def extract_and_update(self, exchange_text: str) -> list[str]:
        sys_prompt = """Extract named entities and concrete attributes from this conversation exchange.
Return ONLY valid JSON:
{"entities": [{"name": "string", "type": "PERSON|ORG|PRODUCT|PROJECT", "attributes": {"key": "value"}}]}"""
        raw = ollama_chat(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": exchange_text},
            ],
            model=self.model,
            temperature=0.0,
            max_tokens=220,
            json_mode=True,
        )
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return []

        updated = []
        for item in data.get("entities", []):
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            attrs = item.get("attributes", {})
            if not name or not isinstance(attrs, dict) or not attrs:
                continue

            # Cocokkan case-insensitive
            existing = next(
                (k for k in self._entities if k.lower() == name.lower()), None
            )
            if existing:
                self._entities[existing].attributes.update(attrs)
                updated.append(existing)
            else:
                self._entities[name] = Entity(
                    name=name,
                    type=str(item.get("type", "CONCEPT")).upper(),
                    attributes=attrs,
                )
                updated.append(name)
        return updated

    def format_system_injection(self) -> str:
        if not self._entities:
            return ""
        lines = ["Known entities & facts from conversation:"]
        for ent in self._entities.values():
            lines.append(f"- {ent.to_context_string()}")
        return "\n".join(lines)


class AutoEntityChatLoop:
    def __init__(self, model: str = "qwen2.5:1.5b"):
        self.model = model
        self.entity_memory = EntityMemory(model=model)
        self.recent_messages: list[dict] = []

    def step(self, user_input: str) -> str:
        # 1. Suntikkan fakta entitas terbaru ke system prompt sebelum memanggil LLM
        base_system = "You are a concise, helpful AI assistant."
        entity_block = self.entity_memory.format_system_injection()
        system_content = (
            f"{base_system}\n\n{entity_block}" if entity_block else base_system
        )

        # Hanya kirim 2 giliran terakhir (4 pesan) untuk menguji ketergantungan pada EntityMemory
        api_messages = [{"role": "system", "content": system_content}]
        api_messages.extend(self.recent_messages[-4:])
        api_messages.append({"role": "user", "content": user_input})

        # 2. Dapatkan jawaban asisten
        assistant_reply = ollama_chat(api_messages, model=self.model, max_tokens=160)

        # 3. Simpan ke window & jalankan ekstraksi entitas otomatis pada pertukaran penuh
        self.recent_messages.append({"role": "user", "content": user_input})
        self.recent_messages.append({"role": "assistant", "content": assistant_reply})

        full_exchange = f"USER: {user_input}\nASSISTANT: {assistant_reply}"
        updated_entities = self.entity_memory.extract_and_update(full_exchange)

        print(f"User      : {user_input}")
        print(f"Assistant : {assistant_reply}")
        print(f"[Auto-Extracted Entities]: {updated_entities}")
        print("-" * 65)
        return assistant_reply


if __name__ == "__main__":
    print("=" * 68)
    print("EXERCISE 2: AUTOMATIC ENTITY EXTRACTION IN CONVERSATION LOOP")
    print("=" * 68 + "\n")

    bot = AutoEntityChatLoop()
    turns = [
        "Hi, I'm Gaby and I'm building an offline educational game called Jelajah Nusantara.",
        "Jelajah Nusantara is built using Ren'Py and teaches traditional musical instruments.",
        "Can you summarize what you know about me and my project?",
    ]

    for t in turns:
        bot.step(t)