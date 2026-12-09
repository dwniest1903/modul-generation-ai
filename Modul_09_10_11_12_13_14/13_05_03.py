import json
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph


class PlanExecuteState(TypedDict):
    input_task: str
    plan: list[str]
    current_step_index: int
    results: list[str]


llm = ChatOllama(model="qwen2.5:1.5b", temperature=0)


def planner_node(state: PlanExecuteState) -> dict:
    prompt = f"Create a simple 3-step plan to accomplish this task: '{state['input_task']}'. Return ONLY a JSON array of strings representing the steps."
    sys_msg = SystemMessage(
        content="You are a planning assistant. Output valid JSON arrays only. Example: [\"Step 1\", \"Step 2\", \"Step 3\"]"
    )

    response = llm.invoke([sys_msg, HumanMessage(content=prompt)])

    try:
        plan = json.loads(response.content.strip())
        if not isinstance(plan, list):
            raise ValueError
    except Exception:
        # Fallback plan jika format output LLM tidak baku
        plan = [
            f"Gather requirements for {state['input_task']}",
            f"Execute main logic for {state['input_task']}",
            f"Verify results for {state['input_task']}",
        ]

    return {"plan": plan, "current_step_index": 0, "results": []}


def executor_node(state: PlanExecuteState) -> dict:
    idx = state["current_step_index"]
    step_to_execute = state["plan"][idx]

    exec_prompt = f"Execute this step and give a concise result: {step_to_execute}"
    res = llm.invoke([HumanMessage(content=exec_prompt)])

    step_result = f"Step {idx + 1} ('{step_to_execute}'): {res.content.strip()}"

    return {
        "results": state["results"] + [step_result],
        "current_step_index": idx + 1,
    }


def should_continue_plan(state: PlanExecuteState) -> str:
    if state["current_step_index"] < len(state["plan"]):
        return "executor"
    return END


# ── Build Graph ────────────────────────────────────────────────────────────
plan_graph = StateGraph(PlanExecuteState)
plan_graph.add_node("planner", planner_node)
plan_graph.add_node("executor", executor_node)

plan_graph.add_edge(START, "planner")
plan_graph.add_edge("planner", "executor")
plan_graph.add_conditional_edges(
    "executor", should_continue_plan, {"executor": "executor", END: END}
)

plan_app = plan_graph.compile()

# ── Run ────────────────────────────────────────────────────────────────────
print("\n=== EXERCISE 3: PlanAndExecute Agent ===")
res_plan = plan_app.invoke({
    "input_task": "Build a simple local RAG system",
    "plan": [],
    "current_step_index": 0,
    "results": [],
})

print("Generated Plan:")
for i, p in enumerate(res_plan["plan"]):
    print(f"  {i + 1}. {p}")

print("\nExecution Results:")
for r in res_plan["results"]:
    print(f"  - {r}")