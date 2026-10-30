import json
import os
from typing import Type

# ── Mematikan Telemetry CrewAI untuk menghilangkan ERROR OpenTelemetry ───────
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import BaseTool
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

# ── 1. Inisialisasi LLM Lokal ────────────────────────────────────────────────
llm = LLM(
    model="ollama/qwen2.5:1.5b",
    base_url="http://localhost:11434",
    temperature=0,
    max_tokens=300,
    stop=["\n\n\n\n"],
)


# ── 2. Custom Web Search Tool ────────────────────────────────────────────────
class WebSearchInput(BaseModel):
    query: str = Field(
        description="The search query string, e.g., 'qwen2.5' or 'crewai'."
    )


class CustomWebSearchTool(BaseTool):
    name: str = "Web Search Tool"
    description: str = (
        "Search the web for technical information. MUST be used to find facts about qwen2.5."
    )
    args_schema: Type[BaseModel] = WebSearchInput

    def _run(self, query: str) -> str:
        mock_database = {
            "qwen2.5": "Qwen2.5 is an open-weight LLM series developed by Alibaba Cloud, featuring strong performance in coding, mathematics, and structured tool use.",
            "crewai": "CrewAI is a framework for orchestrating role-based autonomous AI agents with task delegation and flexible process management.",
        }

        query_clean = query.lower().strip()
        for key, val in mock_database.items():
            if key in query_clean:
                return json.dumps({"query": query, "result": val})

        return json.dumps({
            "query": query,
            "result": "No specific mock records found.",
        })


web_search_tool = CustomWebSearchTool()

print("\n=== EXERCISE 3: Custom WebSearchTool Test ===")

# ── 3. Researcher Agent dengan Tool ──────────────────────────────────────────
researcher = Agent(
    role="Technical Fact-Checker",
    goal="Always call the `Web Search Tool` with action input query 'qwen2.5' to retrieve real facts.",
    backstory="You never answer from memory. You MUST execute `Web Search Tool` first.",
    tools=[web_search_tool],
    llm=llm,
    verbose=True,  # Set True agar proses Action & Tool Input kelihatan di terminal
)

# ── 4. Task dengan Instruksi Tool Execution ──────────────────────────────────
task = Task(
    description="Action required: Execute `Web Search Tool` with input `query='qwen2.5'`. Then output a 1-sentence summary of the result.",
    expected_output="A 1-sentence summary based strictly on the tool's output.",
    agent=researcher,
)

# ── 5. Crew Execution ────────────────────────────────────────────────────────
crew = Crew(
    agents=[researcher], tasks=[task], process=Process.sequential, verbose=False
)

if __name__ == "__main__":
    result = crew.kickoff()
    print("\nFinal Output:")
    print(result)