import json
import operator
import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv
import httpx
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from backend.tools import TOOL_FUNCTIONS, TOOL_SCHEMAS

load_dotenv()

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

SYSTEM_PROMPT = """You are an autonomous AI agent with access to tools: calculator, python_repl, web_search, get_datetime, and save_note.
Use tools whenever they will improve accuracy:
- calculator: for any math
- python_repl: for complex data processing or code execution (print the result!)
- web_search: for current events or facts you are uncertain about
- get_datetime: when the current time or date is needed
- save_note: to record important findings mid-task
Think step by step. Always verify numerical results with calculator or python_repl. When all tool steps are complete, give a clear, complete final answer."""

MAX_ITERATIONS = 10


class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    iteration: int
    session_id: str


def make_agent(model: str = "qwen2.5:1.5b") -> tuple:
    """Build and compile the LangGraph ReAct agent. Returns (app, checkpointer)."""

    def llm_node(state: AgentState) -> dict:
        """Call local Ollama with tool definitions."""
        api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for m in state["messages"]:
            role = m.get("role")
            content = m.get("content", "")
            if role == "user":
                if isinstance(content, list):
                    # Convert tool_result blocks into Ollama 'tool' messages
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "tool_result":
                            api_messages.append({
                                "role": "tool",
                                "content": str(block.get("content", "")),
                            })
                else:
                    api_messages.append({"role": "user", "content": str(content)})
            elif role == "assistant":
                if isinstance(content, str):
                    api_messages.append({"role": "assistant", "content": content})
                elif isinstance(content, list):
                    text_parts = [b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]
                    tool_calls_ollama = []
                    for b in content:
                        if isinstance(b, dict) and b.get("type") == "tool_use":
                            tool_calls_ollama.append({
                                "function": {
                                    "name": b["name"],
                                    "arguments": b["input"],
                                }
                            })
                    msg_dict: dict = {"role": "assistant", "content": "\n".join(text_parts)}
                    if tool_calls_ollama:
                        msg_dict["tool_calls"] = tool_calls_ollama
                    api_messages.append(msg_dict)

        payload = {
            "model": model,
            "stream": False,
            "tools": TOOL_SCHEMAS,
            "options": {"temperature": 0.1},
            "messages": api_messages,
        }

        with httpx.Client(timeout=120.0) as client:
            resp = client.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload)
            resp.raise_for_status()
            msg = resp.json().get("message", {})

        content_blocks = []
        if msg.get("content"):
            content_blocks.append({"type": "text", "text": msg["content"]})

        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            content_blocks.append({
                "type": "tool_use",
                "id": f"call_{state['iteration']}_{idx}",
                "name": fn.get("name", ""),
                "input": args,
            })

        if not content_blocks:
            content_blocks.append({"type": "text", "text": "Task completed."})

        return {
            "messages": [{"role": "assistant", "content": content_blocks}],
            "iteration": state["iteration"] + 1,
        }

    def tool_node(state: AgentState) -> dict:
        """Execute all tool calls requested by the LLM."""
        last_msg = state["messages"][-1]
        content = last_msg["content"]
        tool_results = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                fn_name = block["name"]
                fn_args = dict(block.get("input") or {})
                if fn_name == "save_note":
                    fn_args["session_id"] = state.get("session_id", "default")
                fn = TOOL_FUNCTIONS.get(fn_name)
                try:
                    result = fn(**fn_args) if fn else f"Unknown tool: {fn_name}"
                except Exception as e:
                    result = f"Tool execution error: {e}"
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": str(result),
                })
        return {"messages": [{"role": "user", "content": tool_results}]}

    def route(state: AgentState) -> str:
        if state["iteration"] >= MAX_ITERATIONS:
            return END
        last = state["messages"][-1]
        content = last.get("content", [])
        if isinstance(content, list):
            has_tools = any(isinstance(b, dict) and b.get("type") == "tool_use" for b in content)
            return "tools" if has_tools else END
        return END

    graph = StateGraph(AgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")

    checkpointer = MemorySaver()
    compiled_app = graph.compile(checkpointer=checkpointer)
    return compiled_app, checkpointer


def extract_final_answer(messages: list[dict]) -> str:
    """Extract the last text-only assistant message as the final answer."""
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content", [])
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]
            if texts:
                return "\n".join(texts)
    return "No final answer produced."


def extract_tool_calls(messages: list[dict]) -> list[dict]:
    """Extract tool call records for display in the UI."""
    calls = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for block in (msg.get("content") or []):
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls.append({
                    "tool": block["name"],
                    "input": block["input"],
                })
    return calls
