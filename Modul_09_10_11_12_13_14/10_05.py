from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.retrievers import VectorIndexRetriever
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

# 2. Persiapan Dokumen dengan Metadata
documents = [
    Document(
        text="ChromaDB is an open-source embedding database with a simple Python API.",
        metadata={"tag": "vector-db"},
    ),
    Document(
        text="Pinecone is a managed vector database designed for production workloads.",
        metadata={"tag": "vector-db"},
    ),
    Document(
        text="FAISS is a library by Meta for efficient similarity search on dense vectors.",
        metadata={"tag": "vector-search"},
    ),
    Document(
        text="pgvector adds vector similarity search to PostgreSQL.",
        metadata={"tag": "vector-db"},
    ),
    Document(
        text="Weaviate is an open-source vector database with a GraphQL API.",
        metadata={"tag": "vector-db"},
    ),
]

# 3. Build VectorStoreIndex (Menggunakan nomic-embed-text secara lokal)
index = VectorStoreIndex.from_documents(documents)

# 4. Inisialisasi Independent Retriever (similarity_top_k=3)
retriever = VectorIndexRetriever(index=index, similarity_top_k=3)

# 5. Retrieve Node Tanpa Menyintesis Jawaban (Pure Retrieval Stage)
nodes = retriever.retrieve("open source vector databases")

# 6. Tampilkan Hasil
print("Retrieved nodes:")
for node in nodes:
    print(f" [{node.score:.4f}] {node.text}")
    print(f"   tag: {node.metadata.get('tag')}\n" + "-" * 50)