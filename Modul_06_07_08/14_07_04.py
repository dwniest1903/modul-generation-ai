import os
import time
from crewai import Agent, Crew, LLM, Process, Task
from dotenv import load_dotenv

load_dotenv()

# ── 1. Inisialisasi LLM dengan Parameter Anti-Looping & Stop Sequences ──────
llm = LLM(
    model="ollama/qwen2.5:1.5b",
    base_url="http://localhost:11434",
    temperature=0.3,
    max_tokens=250,  # Mencegah over-generation
    stop=[
        "\n\n\n\n",
        "Therefore, it is not possible",
        "The list can be accessed",
    ],  # Sequences pencegah pengulangan
)

print("\n=== EXERCISE 4: Sequential vs Hierarchical Comparison ===")


# ── 2. Reusable Pipeline Setup Function ──────────────────────────────────────
def build_pipeline():
    worker1 = Agent(
        role="Market Analyst",
        goal="Gather top 3 trends in AI vector databases concisely.",
        backstory="Analyst skilled at picking market trends in short bullet points.",
        llm=llm,
        verbose=False,
    )

    worker2 = Agent(
        role="Tech Writer",
        goal="Draft a short summary of the trends.",
        backstory="Writer specializing in 2-sentence tech summaries without fluff.",
        llm=llm,
        verbose=False,
    )

    t1 = Task(
        description="List top 3 vector DB trends in 2025 in exactly 3 short bullet points.",
        expected_output="3 short bullet points.",
        agent=worker1,
    )

    t2 = Task(
        description="Summarize the trends into a maximum 2-sentence paragraph.",
        expected_output="A concise 2-sentence summary paragraph.",
        agent=worker2,
        context=[t1],
    )

    manager = Agent(
        role="Engineering Manager",
        goal="Coordinate team and ensure direct high quality output.",
        backstory="Experienced team lead who delegates work and avoids repetition.",
        llm=llm,
        allow_delegation=True,
        verbose=False,
    )

    return [worker1, worker2], [t1, t2], manager


if __name__ == "__main__":
    # ── 3. Test Sequential Process ───────────────────────────────────────────
    print("\nRunning Sequential Process...")
    workers, tasks, _ = build_pipeline()
    seq_crew = Crew(
        agents=workers,
        tasks=tasks,
        process=Process.sequential,
        verbose=False,
    )

    t0 = time.perf_counter()
    seq_result = seq_crew.kickoff()
    seq_time = round(time.perf_counter() - t0, 2)

    # ── 4. Test Hierarchical Process ─────────────────────────────────────────
    print("Running Hierarchical Process...")
    workers, tasks, manager = build_pipeline()
    hier_crew = Crew(
        agents=workers,
        tasks=tasks,
        process=Process.hierarchical,
        manager_agent=manager,
        verbose=False,
    )

    t0 = time.perf_counter()
    hier_result = hier_crew.kickoff()
    hier_time = round(time.perf_counter() - t0, 2)

    # ── 5. Results Comparison Summary ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    print(f"Sequential Execution Time   : {seq_time} seconds")
    print(f"Hierarchical Execution Time : {hier_time} seconds")

    print("\n[Analysis]")
    print(
        "- Sequential lebih cepat karena alurnya langsung A -> B tanpa koordinasi ekstra."
    )
    print(
        "- Hierarchical membutuhkan waktu lebih lama karena Manager melakukan eksekusi LLM tambahan untuk evaluasi/delegasi."
    )