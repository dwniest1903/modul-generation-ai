from llama_index.core import Document, Settings, VectorStoreIndex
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

# 2. Persiapan Dokumen
documents = [
    Document(
        text="RAG combines retrieval with generation to answer questions from external knowledge."
    ),
    Document(
        text="Fine-tuning trains a model on new data to improve performance on a specific task."
    ),
    Document(
        text="Prompt engineering optimises the input to an LLM to get better outputs without any training."
    ),
    Document(
        text="Vector databases store high-dimensional embeddings and support fast approximate nearest-neighbour search."
    ),
    Document(
        text="LangChain provides abstractions for building chains, agents, and memory-enabled LLM applications."
    ),
]

# 3. Build VectorStoreIndex (Prose pembuatan embedding dilakukan otomatis oleh nomic-embed-text)
index = VectorStoreIndex.from_documents(documents)

# 4. Buat Query Engine (Mengambil 3 node teratas berdasarkan similaritas)
query_engine = index.as_query_engine(similarity_top_k=3)

# 5. Jalankan Query
response = query_engine.query(
    "What is the difference between RAG and fine-tuning?"
)

# 6. Tampilkan Hasil Sintesis Jawaban dan Node Sumber (Source Nodes)
print("Answer:", response)
print("\nSource nodes:")
for node in response.source_nodes:
    print(f" Score {node.score:.4f}: {node.text[:60]}...")