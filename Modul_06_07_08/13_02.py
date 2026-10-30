import operator
from typing import Annotated, TypedDict
from langgraph.graph import END, START, StateGraph


# 1. Definisi State (Shared State Dict)
# 'operator.add' berfungsi sebagai reducer untuk menumpuk/append messages baru ke list
class AgentState(TypedDict):
    messages: Annotated[list[str], operator.add]
    step_count: int
    final_answer: str


# 2. Definisi Nodes (Fungsi Python yang membaca & memperbarui State)
def think_node(state: AgentState) -> dict:
    thought = (
        f"Step {state['step_count'] + 1}: Menganalisis masalah dan konteks..."
    )
    return {
        "messages": [thought],
        "step_count": state["step_count"] + 1,
    }


def answer_node(state: AgentState) -> dict:
    return {
        "final_answer": "Berdasarkan hasil analisis, solusinya adalah X.",
        "messages": ["Step Selesai: Menyusun jawaban akhir."],
    }


# 3. Conditional Edge (Logika Pengambil Keputusan Control Flow)
def should_continue(state: AgentState) -> str:
    if state["step_count"] < 2:
        return "think"  # Melakukan loop kembali ke think_node
    return "answer"  # Melanjutkannya ke answer_node


# 4. Membangun Graph (StateGraph)
graph = StateGraph(AgentState)

# Menambahkan node
graph.add_node("think", think_node)
graph.add_node("answer", answer_node)

# Menentukan Alur / Edges
graph.add_edge(START, "think")
graph.add_conditional_edges(
    "think", should_continue, {"think": "think", "answer": "answer"}
)
graph.add_edge("answer", END)

# Kompilasi Graph menjadi Executable Application
app = graph.compile()

# 5. Jalankan Application (Invoke)
if __name__ == "__main__":
    print("=" * 60)
    print("MENJALANKAN STATEFUL GRAPH (LANGGRAPH)")
    print("=" * 60)

    initial_state = {"messages": [], "step_count": 0, "final_answer": ""}

    result = app.invoke(initial_state)

    print("\n--- Riwayat Messages (State) ---")
    for msg in result["messages"]:
        print(f"- {msg}")

    print("\n--- Final Answer ---")
    print(result["final_answer"])