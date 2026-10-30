import json
import math
import operator
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

load_dotenv()


# ── 1. Definisi Tools Menggunakan Decorator @tool LangChain ──────────────────
@tool
def calculator(expression: str) -> str:
    """Evaluate a safe mathematical expression using Python syntax."""
    try:
        allowed = {
            k: v for k, v in math.__dict__.items() if not k.startswith("_")
        }
        allowed.update({"abs": abs, "round": round})
        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)
    except Exception as e:
        return f"Error: {e}"


@tool
def token_cost_lookup(model: str) -> str:
    """Return cost per 1M tokens (input and output) for a given LLM model."""
    costs = {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
        "claude-haiku-4-5": {"input": 0.80, "output": 4.00},
    }

    # Penanganan fleksibel untuk pencarian nama model
    model_clean = model.lower().strip()
    if model_clean not in costs:
        return f"Unknown model: {model}. Known: {list(costs.keys())}"

    c = costs[model_clean]
    return json.dumps({
        "model": model_clean,
        "input_per_1M": c["input"],
        "output_per_1M": c["output"],
    })


# Mapping tools untuk eksekusi di tool_node
tools_list = [calculator, token_cost_lookup]
TOOLS = {t.name: t for t in tools_list}


# ── 2. State Definition ──────────────────────────────────────────────────────
class ReActState(TypedDict):
    messages: Annotated[list, operator.add]


# ── 3. Initialize Local LLM (Ollama) & Bind Tools ───────────────────────────
# Menggunakan qwen2.5:1.5b yang sudah terpasang dan mendukung function calling
llm = ChatOllama(model="qwen2.5:1.5b", temperature=0).bind_tools(tools_list)

SYSTEM = SystemMessage(
    content="""You are a helpful AI assistant with access to two tools:
- calculator: for math calculations
- token_cost_lookup: for LLM pricing information

Always use tools when calculations or pricing lookups are needed. Think step by step."""
)


# ── 4. Nodes & Conditional Logic ─────────────────────────────────────────────
def agent_node(state: ReActState) -> dict:
    """Memanggil LLM untuk memutuskan tindakan (memanggil tool atau memberi jawaban akhir)."""
    response = llm.invoke([SYSTEM] + state["messages"])
    return {"messages": [response]}


def tool_node(state: ReActState) -> dict:
    """Mengeksekusi seluruh permintaan tool call dari LLM dan mengembalikan hasilnya."""
    last_msg = state["messages"][-1]
    results = []

    for tool_call in last_msg.tool_calls:
        tool_fn = TOOLS[tool_call["name"]]
        output = tool_fn.invoke(tool_call["args"])
        results.append(
            ToolMessage(content=str(output), tool_call_id=tool_call["id"])
        )

    return {"messages": results}


def should_use_tools(state: ReActState) -> str:
    """Memeriksa apakah pesan terakhir dari LLM berisi permintaan panggilan tool."""
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
        
    return END


# ── 5. Build ReAct Graph ─────────────────────────────────────────────────────
graph = StateGraph(ReActState)

graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "agent")
graph.add_conditional_edges(
    "agent", should_use_tools, {"tools": "tools", END: END}
)
graph.add_edge("tools", "agent")  # Kembali ke agent setelah tool selesai dieksekusi

agent = graph.compile()


# ── 6. Run Example ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("MENJALANKAN REACT AGENT (LANGGRAPH + OLLAMA)")
    print("=" * 60)

    question = """I'm running a pipeline that processes 10,000 requests per day.
Each request uses 800 input tokens and 300 output tokens with gpt-4o.
What is my daily cost in USD?"""

    print(f"\nUser Query:\n{question}\n")
    print("Proses ReAct Loop Berjalan...\n")

    result = agent.invoke({"messages": [HumanMessage(content=question)]})

    print("-" * 60)
    # Cetak jawaban akhir dari Agent
    for msg in result["messages"]:
        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            print("Final Answer:\n", msg.content)