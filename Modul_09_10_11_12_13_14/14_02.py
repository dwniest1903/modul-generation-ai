import os
from crewai import Agent, LLM
from dotenv import load_dotenv

load_dotenv()

# Inisialisasi LLM Lokal menggunakan modul LLM milik CrewAI
llm = LLM(
    model="ollama/qwen2.5:1.5b",
    base_url="http://localhost:11434",
    temperature=0.7,
)

print("=" * 60)
print("MEMBUAT MULTI-AGENT SPECIALISTS (CREWAI)")
print("=" * 60)

# 1. Research Specialist Agent
researcher = Agent(
    role="AI Research Analyst",
    goal="Find accurate and up-to-date information on AI topics.",
    backstory="""You are a senior AI research analyst with 10 years of experience
reading and synthesising academic papers, technical blogs, and release notes.
You are known for being precise, citing sources, and never making things up.""",
    llm=llm,
    verbose=True,
    allow_delegation=False,  # Agent ini tidak mendelegasikan tugas ke agent lain
    max_iter=5,  # Batas maksimum iterasi penalaran
)

# 2. Writing Specialist Agent
writer = Agent(
    role="Technical Content Writer",
    goal="Write clear, accurate, and engaging technical content for developers.",
    backstory="""You are a technical writer with a background in software engineering.
You excel at turning complex AI concepts into practical, well-structured guides.
You always write in active voice, use concrete examples, and avoid jargon.""",
    llm=llm,
    verbose=True,
    allow_delegation=False,
)

# 3. Quality Reviewer Agent
reviewer = Agent(
    role="Content Quality Reviewer",
    goal="Ensure content is accurate, complete, and publication-ready.",
    backstory="""You are a meticulous editor who reviews technical content for
accuracy, clarity, and completeness. You check facts, flag unsupported claims,
and ensure the writing matches the target audience's level.""",
    llm=llm,
    verbose=True,
    allow_delegation=True,  # Reviewer dapat mendelegasikan revisi kembali ke Writer
)

print("\nAgent yang berhasil dibuat:")
print(f"1. {researcher.role} (Delegation: {researcher.allow_delegation})")
print(f"2. {writer.role} (Delegation: {writer.allow_delegation})")
print(f"3. {reviewer.role} (Delegation: {reviewer.allow_delegation})")