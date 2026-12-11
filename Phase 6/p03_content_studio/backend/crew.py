from dataclasses import dataclass
import os
from crewai import Agent, Crew, LLM, Process, Task
from dotenv import load_dotenv
from backend.tools import ResearchSummaryTool, SEOAnalyserTool, WordCountTool

load_dotenv()

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")


@dataclass
class ContentBrief:
    topic: str
    audience: str
    tone: str  # "professional", "conversational", "technical", "educational"
    target_words: int
    primary_keyword: str
    model: str = "ollama/qwen2.5:1.5b"


def build_crew(brief: ContentBrief) -> Crew:
    """Assemble a CrewAI crew for a given content brief using local Ollama."""
    model_name = brief.model if brief.model.startswith("ollama/") else f"ollama/{brief.model}"
    llm = LLM(
        model=model_name,
        base_url=OLLAMA_BASE_URL,
        temperature=0.6,
    )

    word_count_tool = WordCountTool()
    seo_tool = SEOAnalyserTool()
    research_tool = ResearchSummaryTool()

    # ── Agents ────────────────────────────────────────────────────────────────
    researcher = Agent(
        role="Senior Content Researcher",
        goal=f"Research '{brief.topic}' thoroughly for a {brief.audience} audience and produce a structured research brief.",
        backstory=(
            "You are a meticulous researcher with a talent for finding the most relevant "
            "facts, statistics, and insights. You understand what different audiences care about and "
            "tailor your research brief accordingly."
        ),
        llm=llm,
        tools=[research_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=3,
    )

    writer = Agent(
        role="Expert Content Writer",
        goal=f"Write a {brief.target_words}-word {brief.tone} article about '{brief.topic}' for {brief.audience}.",
        backstory=(
            "You are an experienced technical and content writer who transforms research "
            "into compelling, well-structured articles. You write in active voice, use concrete examples, "
            "and structure content with clear H1 and H2 headings."
        ),
        llm=llm,
        tools=[word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=3,
    )

    editor = Agent(
        role="Senior Content Editor",
        goal="Edit the article for clarity, accuracy, flow, and audience fit. Produce a polished final draft.",
        backstory=(
            "You are a sharp editor who improves content without losing the author's voice. "
            "You fix logical gaps, improve transitions, and eliminate redundancy."
        ),
        llm=llm,
        tools=[word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=3,
    )

    seo_specialist = Agent(
        role="SEO Content Specialist",
        goal=f"Optimise the article for search engines targeting the keyword '{brief.primary_keyword}'.",
        backstory=(
            "You are an SEO specialist who improves content discoverability without "
            "compromising readability. You optimise H1/H2 headings, keyword placement, and meta descriptions."
        ),
        llm=llm,
        tools=[seo_tool, word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=3,
    )

    # ── Tasks ─────────────────────────────────────────────────────────────────
    research_task = Task(
        description=(
            f"Research the topic: '{brief.topic}'\n"
            f"Target audience: {brief.audience}\n"
            f"Primary keyword: {brief.primary_keyword}\n\n"
            "Use the Research Topic Summariser tool, then produce a structured research brief with:\n"
            "1. Executive summary (3 sentences)\n"
            "2. Core concepts and statistics\n"
            "3. Recommended article outline with 4 H2 sections"
        ),
        expected_output="A structured markdown research brief with summary, facts, statistics, and H2 outline.",
        agent=researcher,
    )

    writing_task = Task(
        description=(
            f"Write a complete markdown article based on the research brief.\n"
            f"Topic: {brief.topic} | Audience: {brief.audience} | Tone: {brief.tone}\n"
            f"Target word count: ~{brief.target_words} words | Primary keyword: {brief.primary_keyword}\n"
            "Include a compelling # H1 title, an engaging introduction, ## H2 sections, bullet points, "
            "practical examples, and a conclusion. Verify length with Word and Readability Analyser."
        ),
        expected_output=f"A complete, well-structured markdown article of around {brief.target_words} words.",
        agent=writer,
        context=[research_task],
    )

    editing_task = Task(
        description=(
            "Edit the article for publication quality: strengthen the opening hook, improve transitions, "
            "remove redundancy, and ensure consistent formatting. Check readability with Word and Readability Analyser."
        ),
        expected_output="The polished, edited article in markdown format plus a brief 3-bullet editor's note.",
        agent=editor,
        context=[writing_task],
    )

    seo_task = Task(
        description=(
            f"Optimise the edited article for SEO targeting '{brief.primary_keyword}'.\n"
            "1. Run SEO Keyword Analyser on the article\n"
            "2. Ensure the primary keyword appears in the # H1 title and opening paragraph\n"
            "3. Add a 'Key Takeaways' bullet section near the top\n"
            "4. Append a suggested Meta Description (150-160 chars) and SEO Score Summary at the end."
        ),
        expected_output="The final SEO-optimised markdown article followed by Meta Description and SEO Analysis Report.",
        agent=seo_specialist,
        context=[editing_task],
    )

    return Crew(
        agents=[researcher, writer, editor, seo_specialist],
        tasks=[research_task, writing_task, editing_task, seo_task],
        process=Process.sequential,
        verbose=False,
        memory=False,
    )
