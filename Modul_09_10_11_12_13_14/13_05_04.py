import operator
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph


class MemoryAgentState(TypedDict):
    messages: Annotated[list, operator.add]


llm = ChatOllama(model="qwen2.5:1.5b", temperature=0)


def conversation_node(state: MemoryAgentState) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# ── Build Graph with Memory Checkpointer ───────────────────────────────────
builder = StateGraph(MemoryAgentState)
builder.add_node("chatbot", conversation_node)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# Inisialisasi MemorySaver sebagai checkpointer persistence
checkpointer = MemorySaver()
memory_agent = builder.compile(checkpointer=checkpointer)

# ── Run Conversation Turns ─────────────────────────────────────────────────
print("\n=== EXERCISE 4: Multi-Turn Memory Agent ===")

# Konfigurasi Thread ID unik
config = {"configurable": {"thread_id": "session_user_gaby_001"}}

# Sesi 1: Memberikan fakta/informasi baru
print("--- Turn 1 ---")
turn1_input = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Hi! My favorite programming language is Python."),
]
res1 = memory_agent.invoke({"messages": turn1_input}, config=config)
print("User : Hi! My favorite programming language is Python.")
print("Agent:", res1["messages"][-1].content)

# Sesi 2: Menguji apakah agent mengingat informasi dari Sesi 1 pada thread_id yang sama
print("\n--- Turn 2 (New Invocation, Same thread_id) ---")
turn2_input = [
    HumanMessage(content="What is my favorite programming language?")
]
res2 = memory_agent.invoke({"messages": turn2_input}, config=config)
print("User : What is my favorite programming language?")
print("Agent:", res2["messages"][-1].content)