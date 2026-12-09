from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

# 1. Inisialisasi Model Qwen 2.5 via Ollama lokal
llm_qwen = ChatOllama(
    model="qwen2.5",
    temperature=0.7,
    base_url="http://localhost:11434",
)

# 2. Siapkan Pesan (Format pesan tetap sama persis dengan modul)
messages = [
    SystemMessage(content="You are a concise technical assistant."),
    HumanMessage(content="What is LangChain Expression Language?"),
]

# --- 1. Invoke (Penanganan Tunggal/Blocking) ---
print("=== 1. INVOKE RESPONSE ===")
response = llm_qwen.invoke(messages)
print(response.content)
print("\n" + "=" * 40 + "\n")

# --- 2. Stream (Teks Keluar Bertahap/Real-time) ---
print("=== 2. STREAMING RESPONSE ===")
for chunk in llm_qwen.stream(messages):
    print(chunk.content, end="", flush=True)
print("\n\n" + "=" * 40 + "\n")

# --- 3. Batch (Eksekusi Banyak Input Sekaligus) ---
print("=== 3. BATCH RESPONSE ===")
responses = llm_qwen.batch(
    [
        [HumanMessage(content="What is RAG?")],
        [HumanMessage(content="What is a vector database?")],
    ]
)

for r in responses:
    print(f"- {r.content[:80]}...\n")