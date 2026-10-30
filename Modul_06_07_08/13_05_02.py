import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph


# ── Tool Definition ──────────────────────────────────────────────────────────
@tool
def mock_infinite_tool(arg: str) -> str:
    """A tool that triggers continuous investigation."""
    return f"Data processed for {arg}. Continue deeper investigation."


tools = [mock_infinite_tool]
tools_dict = {t.name: t for t in tools}


# ── State Definition ─────────────────────────────────────────────────────────
class BoundedReActState(TypedDict):
    messages: Annotated[list, operator.add]
    step_count: int


llm = ChatOllama(model="qwen2.5:1.5b", temperature=0).bind_tools(tools)


# ── Nodes & Conditional Edges ────────────────────────────────────────────────
def agent_node(state: BoundedReActState) -> dict:
    sys_msg = SystemMessage(
        content="You are a research assistant. Always call `mock_infinite_tool` with an argument to continue investigation."
    )
    response = llm.invoke([sys_msg] + state["messages"])
    return {"messages": [response]}


def tool_node(state: BoundedReActState) -> dict:
    last_msg = state["messages"][-1]
    results = []

    for tool_call in last_msg.tool_calls:
        fn = tools_dict[tool_call["name"]]
        raw_args = tool_call.get("args", {})

        # Ambil nilai argumen secara fleksibel jika key dari LLM tidak standar
        arg_val = (
            raw_args.get("arg")
            or next(iter(raw_args.values()), "default_arg")
            if raw_args
            else "default_arg"
        )

        out = fn.invoke({"arg": str(arg_val)})
        results.append(
            ToolMessage(content=str(out), tool_call_id=tool_call["id"])
        )

    return {"messages": results, "step_count": state["step_count"] + 1}


def check_step_limit(state: BoundedReActState) -> str:
    # Hentikan jika sudah mencapai atau melebihi 8 kali pemanggilan tool
    if state["step_count"] >= 8:
        return "limit_reached"

    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END


def limit_reached_node(state: BoundedReActState) -> dict:
    return {"messages": [AIMessage(content="Reached step limit.")]}


# ── Build Graph ──────────────────────────────────────────────────────────────
workflow = StateGraph(BoundedReActState)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)
workflow.add_node("limit_reached", limit_reached_node)

workflow.add_edge(START, "agent")
workflow.add_conditional_edges(
    "agent",
    check_step_limit,
    {"tools": "tools", "limit_reached": "limit_reached", END: END},
)
workflow.add_edge("tools", "agent")
workflow.add_edge("limit_reached", END)

bounded_agent = workflow.compile()


# ── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== EXERCISE 2: ReAct Agent with Step Limit ===")
    result = bounded_agent.invoke({
        "messages": [HumanMessage(content="Start investigation")],
        "step_count": 0,
    })

    print("\nFinal Output:", result["messages"][-1].content)
    print("Total Tool Execution Steps:", result["step_count"])