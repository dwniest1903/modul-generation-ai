import os
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

# 1. Konfigurasi Settings Global
Settings.llm = Ollama(model="qwen2.5", base_url="http://localhost:11434", temperature=0.1, request_timeout=300.0)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text", base_url="http://localhost:11434")

# 2. Persiapan Folder Contoh & File .txt
DATA_DIR = "./data_txt"
os.makedirs(DATA_DIR, exist_ok=True)

with open(f"{DATA_DIR}/rag_info.txt", "w", encoding="utf-8") as f:
    f.write("RAG combines retrieval systems with generative LLMs to ground answers in private documents.")

with open(f"{DATA_DIR}/llama_info.txt", "w", encoding="utf-8") as f:
    f.write("LlamaIndex is an orchestration framework specialized in data ingestion, indexing, and querying for LLMs.")

# 3. Read & Index Documents
documents = SimpleDirectoryReader(DATA_DIR).load_data()
index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine(similarity_top_k=2)

# 4. Fungsi ask() yang Mengembalikan Jawaban & Nama File Sumber
def ask(question: str) -> dict:
    response = query_engine.query(question)
    
    # Ambil nama file unik dari metadata source_nodes
    source_files = list(set(
        node.metadata.get("file_name") for node in response.source_nodes if "file_name" in node.metadata
    ))
    
    return {
        "question": question,
        "answer": str(response).strip(),
        "source_files": source_files
    }

# 5. Eksekusi
print("=== EXERCISE 1 RESULT ===")
res = ask("What is LlamaIndex used for?")
print(res)