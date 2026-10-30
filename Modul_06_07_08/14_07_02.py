import os
from crewai import Agent, Crew, LLM, Process, Task
from dotenv import load_dotenv

load_dotenv()

# ── 1. Inisialisasi LLM dengan Parameter Anti-Looping & Stop Sequences ──────
llm = LLM(
    model="ollama/qwen2.5:1.5b",
    base_url="http://localhost:11434",
    temperature=0.2,
    max_tokens=350,  # Membatasi token maksimal per respons agar tidak berputar-putar
    stop=[
        "\n\n\n\n",
        "Therefore, it is not possible",
        "The list can be accessed",
    ],  # Stop sequences pencegah looping
)

print("\n=== EXERCISE 2: Code Review Crew ===")

# Snippet Kode yang diuji
target_python_code = """
import sqlite3

def get_user_data(user_input):
    conn = sqlite3.connect('app.db')
    cursor = conn.cursor()
    # Problem 1: Vulnerable to SQL Injection
    query = f"SELECT * FROM users WHERE username = '{user_input}'"
    cursor.execute(query)
    
    # Problem 2: Inefficient fetching & resource leak
    data = cursor.fetchall()
    results = []
    for row in data:
        for i in range(len(data)): # Inefficient nested loop
            results.append(row)
    return results
"""

# ── 2. Agents ────────────────────────────────────────────────────────────────
developer = Agent(
    role="Python Developer",
    goal="Analyze raw code and describe its intended functionality briefly.",
    backstory="Senior Python engineer who provides clear and direct analysis without repeating sentences.",
    llm=llm,
    verbose=False,
)

security_reviewer = Agent(
    role="Security Reviewer",
    goal="Identify security vulnerabilities clearly and concisely.",
    backstory="AppSec specialist dedicated to identifying OWASP vulnerabilities in bullet points.",
    llm=llm,
    verbose=False,
)

performance_reviewer = Agent(
    role="Performance Reviewer",
    goal="Identify performance bottlenecks concise and directly.",
    backstory="Performance engineer focused on optimizing efficiency without fluff.",
    llm=llm,
    verbose=False,
)

lead = Agent(
    role="Tech Lead Reviewer",
    goal="Consolidate feedback into a short Code Review Report with refactored code.",
    backstory="Experienced engineering lead providing concise code reviews.",
    llm=llm,
    verbose=False,
)

# ── 3. Tasks dengan Instruksi Batasan Ringkas ────────────────────────────────
dev_task = Task(
    description=f"Analyze this Python snippet and summarize in 2 sentences what it tries to do:\n```python\n{target_python_code}\n```",
    expected_output="A 2-sentence summary of functional analysis.",
    agent=developer,
)

sec_task = Task(
    description="Review the code and list max 2 critical security flaws in bullet points.",
    expected_output="Bullet points of security flaws.",
    agent=security_reviewer,
    context=[dev_task],
)

perf_task = Task(
    description="Review the code and list max 2 performance bottlenecks in bullet points.",
    expected_output="Bullet points of performance issues.",
    agent=performance_reviewer,
    context=[dev_task],
)

lead_task = Task(
    description="Consolidate the security and performance feedback into a short Code Review Report. Provide only the corrected, refactored Python code snippet.",
    expected_output="A brief report with Issue Summary and clean Refactored Code snippet.",
    agent=lead,
    context=[sec_task, perf_task],
)

# ── 4. Crew Execution ────────────────────────────────────────────────────────
code_review_crew = Crew(
    agents=[developer, security_reviewer, performance_reviewer, lead],
    tasks=[dev_task, sec_task, perf_task, lead_task],
    process=Process.sequential,
    verbose=False,
)

if __name__ == "__main__":
    result = code_review_crew.kickoff()
    print("\n=== FINAL CODE REVIEW REPORT ===")
    print(result)