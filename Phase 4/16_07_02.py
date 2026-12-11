import json
from typing import Any
import urllib.request
from pydantic import BaseModel, Field


METADATA_SCHEMA = {
    "category": "Document type: tutorial, reference, benchmark, case_study",
    "year": "Publication year as integer (e.g., 2023, 2024, 2025)",
    "language": "Programming language: python, javascript, rust, go",
    "difficulty": "Target skill level: beginner, intermediate, advanced",
    "author": "Author first name in lowercase: alice, bob, charlie",
}


class FilterCondition(BaseModel):
    field: str
    operator: str
    value: Any


class SelfQueryOutput(BaseModel):
    semantic_query: str
    filters: list[FilterCondition] = Field(default_factory=list)


def parse_self_query(query: str, model: str = "qwen2.5:1.5b") -> SelfQueryOutput:
    schema_txt = "\n".join(f"- {k}: {v}" for k, v in METADATA_SCHEMA.items())
    system = f"""Extract the core semantic search topic and metadata filters from the query.
Allowed fields:
{schema_txt}

Rules:
- Operators allowed: eq, gt, gte, lt, lte
- Lowercase all string values (e.g. "python", "alice", "tutorial").
- Convert years to integer (e.g. 2024).
- Return ONLY JSON:
{{"semantic_query": "...", "filters": [{{"field": "...", "operator": "eq|gt|gte|lt|lte", "value": ...}}]}}"""

    payload = json.dumps(
        {
            "model": model,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0, "num_predict": 220},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": query},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        raw = json.loads(resp.read().decode("utf-8"))["message"]["content"]

    data = json.loads(raw)
    cleaned = []
    for f in data.get("filters", []):
        if isinstance(f, dict) and f.get("field") in METADATA_SCHEMA:
            val = f.get("value")
            if f["field"] == "year" and isinstance(val, str) and val.isdigit():
                val = int(val)
            elif isinstance(val, str):
                val = val.lower().strip()
            cleaned.append(
                {
                    "field": f["field"],
                    "operator": f.get("operator", "eq"),
                    "value": val,
                }
            )
    return SelfQueryOutput(
        semantic_query=data.get("semantic_query", query), filters=cleaned
    )


# ── 15 Test Queries & Expected Filters ───────────────────────────────────────
TEST_SUITE = [
    ("Find Python tutorials about vector databases", {("language", "eq", "python"), ("category", "eq", "tutorial")}),
    ("Show Rust benchmarks from 2024", {("language", "eq", "rust"), ("category", "eq", "benchmark"), ("year", "eq", 2024)}),
    ("Beginner guides on RAG written by Alice", {("difficulty", "eq", "beginner"), ("author", "eq", "alice")}),
    ("Advanced reference docs for Go concurrency", {("difficulty", "eq", "advanced"), ("category", "eq", "reference"), ("language", "eq", "go")}),
    ("Case studies published after 2023", {("category", "eq", "case_study"), ("year", "gt", 2023)}),
    ("Intermediate JavaScript tutorials by Bob", {("difficulty", "eq", "intermediate"), ("language", "eq", "javascript"), ("category", "eq", "tutorial"), ("author", "eq", "bob")}),
    ("Python reference documentation from 2025", {("language", "eq", "python"), ("category", "eq", "reference"), ("year", "eq", 2025)}),
    ("Articles by Charlie on hybrid search", {("author", "eq", "charlie")}),
    ("Benchmarks written before 2024", {("category", "eq", "benchmark"), ("year", "lt", 2024)}),
    ("Beginner Python case studies", {("difficulty", "eq", "beginner"), ("language", "eq", "python"), ("category", "eq", "case_study")}),
    ("Advanced Rust tutorials by Alice from 2024", {("difficulty", "eq", "advanced"), ("language", "eq", "rust"), ("category", "eq", "tutorial"), ("author", "eq", "alice"), ("year", "eq", 2024)}),
    ("Go benchmarks published in 2023", {("language", "eq", "go"), ("category", "eq", "benchmark"), ("year", "eq", 2023)}),
    ("Intermediate reference guides by Bob", {("difficulty", "eq", "intermediate"), ("category", "eq", "reference"), ("author", "eq", "bob")}),
    ("JavaScript case studies from 2025", {("language", "eq", "javascript"), ("category", "eq", "case_study"), ("year", "eq", 2025)}),
    ("How does cosine similarity work in embeddings?", set()),  # Pure semantic, no filters
]


if __name__ == "__main__":
    print("=" * 75)
    print("EXERCISE 2: SELF-QUERY VERIFICATION ON 15 TEST QUERIES (5 FIELDS)")
    print("=" * 75)

    exact_matches = 0
    for idx, (query, expected_set) in enumerate(TEST_SUITE, start=1):
        parsed = parse_self_query(query)
        extracted_set = {(f.field, f.operator, f.value) for f in parsed.filters}
        is_match = extracted_set == expected_set
        if is_match:
            exact_matches += 1

        status = "PASS" if is_match else "DIFF"
        print(f"[{status}] Q{idx:02d}: {query}")
        print(f"       Semantic : '{parsed.semantic_query}'")
        print(f"       Extracted: {sorted(list(extracted_set))}")
        if not is_match:
            print(f"       Expected : {sorted(list(expected_set))}")

    accuracy = (exact_matches / len(TEST_SUITE)) * 100
    print("\n" + "-" * 75)
    print(f"Filter Extraction Accuracy: {exact_matches}/{len(TEST_SUITE)} ({accuracy:.1f}%)")