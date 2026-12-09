import os
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

load_dotenv()

# Konfigurasi Global LlamaIndex menggunakan Ollama Lokal
# 1. LLM untuk penciptaan teks / sintesis jawaban
Settings.llm = Ollama(
    model="qwen2.5",
    base_url="http://localhost:11434",
    temperature=0.1,
    request_timeout=120.0,
)

# 2. Embedding Model untuk indexing data
Settings.embed_model = OllamaEmbedding(
    model_name="nomic-embed-text",
    base_url="http://localhost:11434",
)

# 3. Pengaturan Ukuran Pemotongan Teks (Chunking)
Settings.chunk_size = 512  # Ukuran token per chunk
Settings.chunk_overlap = 64  # Overlap token antar chunk

print("=== LlamaIndex Settings Berhasil Dikonfigurasi secara Lokal! ===")