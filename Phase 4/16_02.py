import json
from typing import Any
import urllib.request
from pydantic import BaseModel, Field


class MetadataFilter(BaseModel):
    field: str = Field(description="Metadata field name to filter on")
    operator: str = Field(
        description="Comparison operator: eq, ne, gt, gte, lt, lte, in"
    )
    value: Any = Field(description="Value to compare against")


class ParsedQuery(BaseModel):
    semantic_query: str = Field(
        description="The core semantic search query, stripped of filter conditions"
    )
    filters: list[MetadataFilter] = Field(
        default_factory=list,
        description="Metadata filters to apply before semantic search",
    )
    explanation: str = Field(
        default="",
        description="Brief explanation of what was extracted",
    )


def self_query_parse(
    natural_language_query: str,
    available_metadata_fields: dict[str, str],
    model: str = "qwen2.5:1.5b",
    base_url: str = "http://localhost:11434",
) -> ParsedQuery:
    """
    Parse a natural language query into a semantic query + metadata filters
    using local Ollama with JSON mode.
    """
    fields_desc = "\n".join(
        f"  - {name}: {desc}" for name, desc in available_metadata_fields.items()
    )

    system_prompt = f"""You parse natural language queries into structured search queries.
Extract the core semantic intent and any metadata filters.
Only use field names listed below. Normalize string values to lowercase (e.g., "python", "tutorial"). Convert year values to integers (e.g., 2024).

Available metadata fields:
{fields_desc}

Return ONLY valid JSON matching this exact schema:
{{
  "semantic_query": "string - the core topic to search for",
  "filters": [
    {{"field": "field_name", "operator": "eq|ne|gt|gte|lt|lte|in", "value": "value"}}
  ],
  "explanation": "string - what you extracted"
}}"""

    payload = json.dumps(
        {
            "model": model,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": 250,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": natural_language_query},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req) as resp:
        resp_data = json.loads(resp.read().decode("utf-8"))
        content = resp_data["message"]["content"]

    data = json.loads(content)

    # Sanitasi ringan untuk model kecil agar field & tipe data sesuai
    valid_fields = set(available_metadata_fields.keys())
    cleaned_filters = []
    for f in data.get("filters", []):
        if isinstance(f, dict) and f.get("field") in valid_fields:
            val = f.get("value")
            if f["field"] == "year" and isinstance(val, str) and val.isdigit():
                val = int(val)
            elif isinstance(val, str):
                val = val.lower().strip()
            cleaned_filters.append(
                {
                    "field": f["field"],
                    "operator": f.get("operator", "eq"),
                    "value": val,
                }
            )

    data["filters"] = cleaned_filters
    return ParsedQuery(**data)


def apply_filters_to_chroma(filters: list[MetadataFilter]) -> dict | None:
    """Convert ParsedQuery filters to ChromaDB where clause."""
    if not filters:
        return None

    op_map = {
        "eq": "$eq",
        "ne": "$ne",
        "gt": "$gt",
        "gte": "$gte",
        "lt": "$lt",
        "lte": "$lte",
        "in": "$in",
    }

    valid_clauses = []
    for f in filters:
        chroma_op = op_map.get(f.operator, "$eq")
        valid_clauses.append({f.field: {chroma_op: f.value}})

    if len(valid_clauses) == 1:
        return valid_clauses[0]

    return {"$and": valid_clauses}


if __name__ == "__main__":
    print("=" * 65)
    print("MODULE 16.2 - SELF-QUERY RETRIEVAL PARSER (LOCAL OLLAMA)")
    print("=" * 65)

    METADATA_FIELDS = {
        "category": "Document category: tutorial, reference, case_study, benchmark",
        "year": "Publication year as integer (e.g. 2024)",
        "language": "Programming language: python, javascript, rust, etc.",
        "difficulty": "Content difficulty: beginner, intermediate, advanced",
    }

    queries = [
        "Find Python tutorials about RAG from 2024",
        "Advanced benchmarks comparing LLM retrieval methods",
        "Beginner-friendly introduction to vector databases",
    ]

    for query in queries:
        parsed = self_query_parse(query, METADATA_FIELDS)
        chroma_filter = apply_filters_to_chroma(parsed.filters)
        print(f"\nQuery         : {query}")
        print(f"Semantic      : {parsed.semantic_query}")
        print(f"Chroma filter : {chroma_filter}")
        print(f"Explanation   : {parsed.explanation}")