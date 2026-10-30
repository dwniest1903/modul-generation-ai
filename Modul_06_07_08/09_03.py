from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

# Inisialisasi Model Qwen 2.5 via Ollama lokal
llm = ChatOllama(model="qwen2.5", base_url="http://localhost:11434")

# --- 1. Simple Template ---
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a {role}. Answer in {language}."),
        ("human", "{question}"),
    ]
)

# Format ke dalam bentuk pesan (untuk diinspeksi)
msgs = prompt.format_messages(
    role="Python tutor",
    language="Indonesian",
    question="What is a generator?",
)

print("=== 1. FORMATTED SIMPLE MESSAGES ===")
print(msgs)

# Jalankan prompt sederhana ke model
response1 = llm.invoke(msgs)
print("\nJawaban Model:")
print(response1.content)
print("\n" + "=" * 40 + "\n")


# --- 2. Template dengan Conversation History Placeholder ---
chat_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Today's context: {context}"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ]
)

formatted = chat_prompt.format_messages(
    context="User is learning about RAG",
    history=[
        HumanMessage(content="What is retrieval?"),
    ],
    input="How is it different from fine-tuning?",
)

print("=== 2. CHAT TEMPLATE WITH HISTORY ===")
print(f"Total messages in formatted prompt: {len(formatted)}")

# Jalankan prompt berantai ke model
response2 = llm.invoke(formatted)
print("\nJawaban Model:")
print(response2.content)