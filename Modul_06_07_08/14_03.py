import json
from typing import Type
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


# ── 1. Tool 1: Token Cost Calculator ────────────────────────────────────────
class TokenCostCalculatorInput(BaseModel):
    model: str = Field(description="LLM model name, e.g. 'gpt-4o'")
    input_tokens: int = Field(description="Number of input tokens")
    output_tokens: int = Field(description="Number of output tokens")


class TokenCostCalculator(BaseTool):
    name: str = "Token Cost Calculator"
    description: str = (
        "Calculate the USD cost of an LLM API call given model name and token counts."
    )
    args_schema: Type[BaseModel] = TokenCostCalculatorInput

    def _run(self, model: str, input_tokens: int, output_tokens: int) -> str:
        pricing = {
            "gpt-4o": {"input": 2.50, "output": 10.00},
            "gpt-4o-mini": {"input": 0.15, "output": 0.60},
            "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
        }

        model_clean = model.lower().strip()
        if model_clean not in pricing:
            return f"Unknown model: {model}"

        p = pricing[model_clean]
        cost = (
            input_tokens * p["input"] + output_tokens * p["output"]
        ) / 1_000_000

        return json.dumps({
            "model": model_clean,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": round(cost, 6),
        })


# ── 2. Tool 2: Model Context Window Lookup ──────────────────────────────────
class ModelContextLookupInput(BaseModel):
    model: str = Field(description="LLM model name")


class ModelContextLookup(BaseTool):
    name: str = "Model Context Window Lookup"
    description: str = "Look up the context window size (in tokens) of an LLM."
    args_schema: Type[BaseModel] = ModelContextLookupInput

    def _run(self, model: str) -> str:
        windows = {
            "gpt-4o": 128_000,
            "gpt-4o-mini": 128_000,
            "claude-sonnet-4-5": 200_000,
            "claude-opus-4-5": 200_000,
            "gemini-1.5-pro": 1_000_000,
        }

        model_clean = model.lower().strip()
        tokens = windows.get(model_clean, "Unknown")

        return json.dumps({
            "model": model_clean,
            "context_window_tokens": tokens,
        })


# ── Inisialisasi Tool Objek ──────────────────────────────────────────────────
cost_tool = TokenCostCalculator()
context_tool = ModelContextLookup()

# ── Pengujian Eksekusi Langsung (Unit Test Tools) ──────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("PENGUJAN CUSTOM TOOLS CREWAI")
    print("=" * 60)

    # Test Cost Tool
    res_cost = cost_tool._run(
        model="gpt-4o", input_tokens=10000, output_tokens=2500
    )
    print("Hasil Cost Calculator:")
    print(res_cost)

    # Test Context Tool
    res_context = context_tool._run(model="claude-sonnet-4-5")
    print("\nHasil Context Lookup:")
    print(res_context)