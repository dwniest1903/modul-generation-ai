import os
from crewai import Agent, Crew, LLM, Process, Task
from dotenv import load_dotenv

load_dotenv()

# ── 1. Inisialisasi LLM Lokal (CrewAI via Ollama) ────────────────────────────
llm = LLM(
    model="ollama/qwen2.5:1.5b",
    base_url="http://localhost:11434",
    temperature=0.7,
)

print("=" * 60)
print("CREWAI HIERARCHICAL PROCESS WITH MANAGER AGENT")
print("=" * 60)

# ── 2. Manager Agent (Mendelegasikan Pekerjaan ke Sub-Agent) ─────────────────
manager = Agent(
    role="AI Content Production Manager",
    goal="Coordinate a team to produce high-quality AI content efficiently.",
    backstory="""You are an experienced content production manager who excels at
breaking down projects, assigning work to the right specialist, and ensuring
quality standards are met before publication.""",
    llm=llm,
    allow_delegation=True,  # Harus True agar Manager bisa mendelegasikan tugas
    verbose=False,
)

# ── 3. Worker Agents ─────────────────────────────────────────────────────────
researcher = Agent(
    role="AI Research Analyst",
    goal="Research AI topics thoroughly.",
    backstory="Senior researcher specialising in LLM systems and RAG.",
    llm=llm,
    verbose=False,
)

writer = Agent(
    role="Technical Writer",
    goal="Write developer-focused technical content.",
    backstory="Technical writer with Python and ML experience.",
    llm=llm,
    verbose=False,
)

# ── 4. Main Task ─────────────────────────────────────────────────────────────
main_task = Task(
    description="""Produce a complete technical brief on 'Vector Databases for RAG in Production'.
Include: what they are, how to choose one, and three implementation best practices.""",
    expected_output="A structured technical brief in Markdown, 400-500 words.",
    agent=manager,  # Manager bertanggung jawab atas penyelesaian akhir tugas
)

# ── 5. Inisialisasi Hierarchical Crew ────────────────────────────────────────
crew = Crew(
    agents=[researcher, writer],  # Workers di dalam tim
    tasks=[main_task],
    process=Process.hierarchical,  # Alur hierarki
    manager_agent=manager,  # Menunjuk Manager sebagai pengontrol
    verbose=False,
)

# ── 6. Execute Crew ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Memulai proses hierarki (Manager sedang mendelegasikan tugas)...")
    result = crew.kickoff()

    print("\n=== FINAL CREW RESULT ===")
    print(result)