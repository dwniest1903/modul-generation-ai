import json
import os
from typing import Type

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import BaseTool
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

# ── 1. Inisialisasi LLM Lokal (CrewAI via Ollama) ────────────────────────────
llm = LLM(
    model="ollama/qwen2.5:1.5b",
    base_url="http://localhost:11434",
    temperature=0.7,
)


# ── 2. Definisi Custom Tools ─────────────────────────────────────────────────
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
            "cost_usd": round(cost, 6),
        })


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
        }
        model_clean = model.lower().strip()
        tokens = windows.get(model_clean, "Unknown")
        return json.dumps({
            "model": model_clean,
            "context_window_tokens": tokens,
        })


cost_tool = TokenCostCalculator()
context_tool = ModelContextLookup()


# ── 3. Definisi Agents dengan Tools ──────────────────────────────────────────
researcher = Agent(
    role="AI Research Analyst",
    goal="Find accurate information on AI topics.",
    backstory="Senior AI research analyst with expertise in LLM systems.",
    llm=llm,
    tools=[context_tool],
    verbose=False,
    max_iter=5,
)

writer = Agent(
    role="Technical Content Writer",
    goal="Write clear technical content for developers.",
    backstory="Technical writer with a software engineering background.",
    llm=llm,
    tools=[cost_tool],
    verbose=False,
    max_iter=5,
)

reviewer = Agent(
    role="Content Quality Reviewer",
    goal="Ensure content is accurate and publication-ready.",
    backstory="Meticulous editor who reviews technical AI content.",
    llm=llm,
    verbose=False,
    max_iter=5,
)


# ── 4. Definisi Tasks ────────────────────────────────────────────────────────
def make_tasks(researcher, writer, reviewer):
    research_task = Task(
        description="Research the current state of RAG (Retrieval-Augmented Generation) in 2024-2025.",
        expected_output="A structured research report on RAG architecture and variants.",
        agent=researcher,
    )

    writing_task = Task(
        description="Write a concise developer guide titled 'Building Production RAG Systems'.",
        expected_output="A developer guide in Markdown format.",
        agent=writer,
        context=[research_task],
    )

    review_task = Task(
        description="Review the developer guide for technical accuracy, clarity, and completeness.",
        expected_output="A quality review report with final assessment.",
        agent=reviewer,
        context=[writing_task],
    )

    return research_task, writing_task, review_task


research_task, writing_task, review_task = make_tasks(
    researcher, writer, reviewer
)


# ── 5. Inisialisasi & Eksekusi Crew ──────────────────────────────────────────
crew = Crew(
    agents=[researcher, writer, reviewer],
    tasks=[research_task, writing_task, review_task],
    process=Process.sequential,  # Eksekusi sekuensial berurutan
    verbose=False,
    memory=False,
)

if __name__ == "__main__":
    print("=" * 60)
    print("MENJALANKAN CREW EXECUTION (KICKOFF)")
    print("=" * 60)
    print("Sedang memproses alur multi-agent...")

    result = crew.kickoff()

    print("\n=== CREW OUTPUT ===")
    print(result)

    print("\n=== TASK OUTPUTS ===")
    for task in crew.tasks:
        print(f"\n--- {task.agent.role} ---")
        if task.output:
            print(str(task.output)[:200], "...")