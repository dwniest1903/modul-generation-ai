from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama

# 1. Inisialisasi Model Qwen 2.5 via Ollama lokal
llm = ChatOllama(
    model="qwen2.5",
    temperature=0.7,
    base_url="http://localhost:11434",
)

parser = StrOutputParser()

# 2. Template Prompt dengan MessagesPlaceholder untuk Riwayat Chat
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful AI tutor. Be concise."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ]
)

chain = prompt | llm | parser

# 3. Memory Store berbasis Session ID
store: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


# 4. Bungkus Chain dengan Manajemen Riwayat (RunnableWithMessageHistory)
chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# 5. Konfigurasi Session ID
config = {"configurable": {"session_id": "user-123"}}

# --- Turn 1 ---
r1 = chain_with_history.invoke({"input": "What is RAG?"}, config=config)
print("Turn 1:", r1[:100])
print("-" * 50)

# --- Turn 2 (Model mengingat konteks Turn 1) ---
r2 = chain_with_history.invoke(
    {"input": "What are the main components I just asked about?"}, config=config
)
print("Turn 2:", r2[:100])
print("-" * 50)

# --- Inspeksi Riwayat Pesan ---
history = get_session_history("user-123")
print(f"Messages in history: {len(history.messages)}")