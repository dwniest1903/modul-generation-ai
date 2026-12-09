from llama_index.core import (
    Document,
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

# 1. Konfigurasi Settings Global dengan Ollama Lokal
Settings.llm = Ollama(
    model="qwen2.5",
    base_url="http://localhost:11434",
    temperature=0.1,
    request_timeout=120.0,
)

Settings.embed_model = OllamaEmbedding(
    model_name="nomic-embed-text",
    base_url="http://localhost:11434",
)

# 2. Path direktori penyimpanan lokal (Persist Directory)
PERSIST_DIR = "./llama_index_store"

# 3. Build dan Simpan Index ke Disk (Persist)
documents = [
    Document(text="LlamaIndex persists indexes to disk as JSON files."),
    Document(text="Loading a persisted index avoids re-embedding on every run."),
]

index = VectorStoreIndex.from_documents(documents)
index.storage_context.persist(persist_dir=PERSIST_DIR)
print(f"Index saved to {PERSIST_DIR}\n" + "-" * 50)

# 4. Muat Ulang Index dari Disk (Tanpa Re-embedding Ulang)
storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
loaded_index = load_index_from_storage(storage_context)

# 5. Jalankan Query Engine dari Index yang Dimuat
query_engine = loaded_index.as_query_engine()
response = query_engine.query("How does LlamaIndex handle persistence?")

# 6. Tampilkan Hasil
print("After reload:", response)