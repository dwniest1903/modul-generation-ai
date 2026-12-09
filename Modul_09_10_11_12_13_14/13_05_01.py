import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

# List global untuk menyimpan catatan hasil riset
NOTES_DATABASE = []


# ── Tools ──────────────────────────────────────────────────────────────────
@tool
def web_search(query: str) -> str:
    """Mock web search function that returns fixed research information."""
    return (
        f"Search results for '{query}':\n"
        "1. LangGraph is a framework for building stateful, multi-actor applications with LLMs.\n"
        "2. It uses graphs with nodes (functions) and edges (control flow) to model cyclic agent workflows.\n"
        "3. Key features include built-in persistence, time-travel, and human-in-the-loop capabilities."
    )


@tool
def save_note(content: str) -> str:
    """Saves structured research notes into the database."""
    NOTES_DATABASE.append(content)
    return f"Note saved successfully. Total notes: {len(NOTES_DATABASE)}"


# ── State & Agent Setup ───────────────────────────────────────────────────
class ResearchState(TypedDict):
    messages: Annotated[list, operator.add]
    topic: str


llm = ChatOllama(model="qwen2.5:1.5b", temperature=0)


def research_node(state: ResearchState) -> dict:
    prompt = f"Perform research on '{state['topic']}'. First, search for information using web_search, summarise the findings, and save the structured note using save_note."
    system_msg = SystemMessage(
        content="You are a research agent. Use web_search to find facts, write a concise summary, and use save_note to store your summary."
    )

    # Memanggil tool web search
    search_res = web_search.invoke({"query": state["topic"]})

    # Menggunakan LLM untuk merangkum hasil pencarian
    summary_response = llm.invoke([
        system_msg,
        HumanMessage(content=f"Summarise these research results:\n{search_res}"),
    ])

    # Menyimpan catatan
    save_res = save_note.invoke({"content": summary_response.content})

    return {
        "messages": [
            AIMessage(
                content=f"Research Completed!\n\nSummary:\n{summary_response.content}\n\nStatus: {save_res}"
            )
        ]
    }


# ── Build Graph ────────────────────────────────────────────────────────────
builder = StateGraph(ResearchState)
builder.add_node("researcher", research_node)
builder.add_edge(START, "researcher")
builder.add_edge("researcher", END)
research_graph = builder.compile()

# ── Run ────────────────────────────────────────────────────────────────────
print("=== EXERCISE 1: Research Agent ===")
res = research_graph.invoke({
    "messages": [],
    "topic": "LangGraph features and architecture",
})
print(res["messages"][-1].content)
print("\nSaved Notes in Database:", NOTES_DATABASE)