import os
from crewai import Agent, Crew, LLM, Process, Task
from dotenv import load_dotenv

load_dotenv()

# ── 1. Inisialisasi LLM Lokal dengan Parameter Anti-Looping ─────────────────
llm = LLM(
    model="ollama/qwen2.5:1.5b",
    base_url="http://localhost:11434",
    temperature=0.3,  # Temperature lebih rendah agar jawaban lebih fokus
    stop=["\n\n\n", "Therefore, it is not possible"],  # Stop sequence jika mendeteksi pengulangan
)

print("=" * 60)
print("EXERCISE 1: TECHNICAL BLOG POST PIPELINE (CREWAI)")
print("=" * 60)

# ── 2. Definisi Agents ───────────────────────────────────────────────────────
researcher = Agent(
    role="Technical Researcher",
    goal="Find key points comparing Fine-Tuning and RAG concise and factually.",
    backstory="You are a senior AI researcher. You give clear, direct, non-repetitive summaries.",
    llm=llm,
    verbose=False,
)

outline_writer = Agent(
    role="Outline Architect",
    goal="Structure research findings into a simple, clear blog outline.",
    backstory="You design clean blog post structures using headers.",
    llm=llm,
    verbose=False,
)

full_writer = Agent(
    role="Full Content Writer",
    goal="Expand the outline into a brief technical blog post.",
    backstory="You write engaging technical articles without repeating sentences.",
    llm=llm,
    verbose=False,
)

# ── 3. Definisi Tasks ────────────────────────────────────────────────────────
topic = "The practical guide to fine-tuning vs RAG"

research_task = Task(
    description=f"Research '{topic}'. Compare Fine-Tuning vs RAG in 4 concise bullet points covering cost, latency, update frequency, and hallucinations.",
    expected_output="Exactly 4 concise bullet points summarizing the comparison.",
    agent=researcher,
)

outline_task = Task(
    description="Create a simple Markdown outline (3 sections max) based on the research summary.",
    expected_output="A short Markdown outline with headers.",
    agent=outline_writer,
    context=[research_task],
)

writing_task = Task(
    description="Write a short developer blog post (max 300 words) based on the outline. Do NOT repeat paragraphs.",
    expected_output="A complete, concise technical blog post in Markdown format.",
    agent=full_writer,
    context=[outline_task],
)

# ── 4. Inisialisasi dan Eksekusi Crew ────────────────────────────────────────
blog_crew = Crew(
    agents=[researcher, outline_writer, full_writer],
    tasks=[research_task, outline_task, writing_task],
    process=Process.sequential,
    verbose=False,
)

if __name__ == "__main__":
    print(f"Running content pipeline on: '{topic}'...\n")
    result = blog_crew.kickoff()

    print("\n=== FINAL BLOG POST OUTPUT ===")
    print(result)