from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import (
    ResponseMode,
    get_response_synthesizer,
)
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

# 1. Konfigurasi Settings Global dengan Ollama Lokal
Settings.llm = Ollama(
    model="qwen2.5",
    base_url="http://localhost:11434",
    temperature=0.1,
    request_timeout=300.0,
)

Settings.embed_model = OllamaEmbedding(
    model_name="nomic-embed-text",
    base_url="http://localhost:11434",
)

# 2. Persiapan Dokumen
documents = [
    Document(
        text="HNSW (Hierarchical Navigable Small World) is the graph algorithm powering most modern vector search."
    ),
    Document(
        text="IVF (Inverted File Index) partitions vectors into clusters for fast approximate search."
    ),
    Document(
        text="PQ (Product Quantisation) compresses vectors to reduce memory usage at the cost of recall."
    ),
    Document(
        text="Exact nearest-neighbour search guarantees correctness but is O(n) - unusable at scale."
    ),
]

# 3. Build VectorStoreIndex
index = VectorStoreIndex.from_documents(documents)
retriever = VectorIndexRetriever(index=index, similarity_top_k=2)

# 4. Pengujian Berbagai ResponseMode
print("=== DEMO RESPONSE MODES ===")
for mode in [ResponseMode.COMPACT, ResponseMode.TREE_SUMMARIZE]:
    synthesiser = get_response_synthesizer(response_mode=mode)
    engine = RetrieverQueryEngine(
        retriever=retriever, response_synthesizer=synthesiser
    )

    resp = engine.query("What algorithms are used in vector search?")
    print(f"[{mode}] {str(resp)[:120]}...\n" + "-" * 50)