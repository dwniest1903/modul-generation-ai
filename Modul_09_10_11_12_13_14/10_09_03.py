from llama_index.core import Document, VectorStoreIndex, Settings
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

Settings.llm = Ollama(model="qwen2.5", base_url="http://localhost:11434", temperature=0.1, request_timeout=300.0)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text", base_url="http://localhost:11434")

# 1. Documents dengan Metadata
corpus = [
    Document(text="Nomic Embed is a powerful open-source embedding model released in 2024.", metadata={"year": 2024, "topic": "embeddings"}),
    Document(text="Text-embedding-3 was released by OpenAI in 2024 with adjustable dimensions.", metadata={"year": 2024, "topic": "embeddings"}),
    Document(text="BERT embeddings pioneered contextual representations back in 2018.", metadata={"year": 2018, "topic": "embeddings"}),
    Document(text="Llama 3 was released in 2024 focusing on generative LLM tasks.", metadata={"year": 2024, "topic": "llm"}),
]

index = VectorStoreIndex.from_documents(corpus)

# 2. Fungsi Filter Metadata
def retrieve_with_filter(query: str, year: int, topic: str):
    filters = MetadataFilters(
        filters=[
            ExactMatchFilter(key="year", value=year),
            ExactMatchFilter(key="topic", value=topic),
        ]
    )
    
    retriever = index.as_retriever(similarity_top_k=5, filters=filters)
    nodes = retriever.retrieve(query)
    
    print(f"Query: '{query}' | Filter: year={year}, topic='{topic}'")
    print(f"Retrieved {len(nodes)} node(s):")
    for n in nodes:
        print(f" - [{n.score:.4f}] {n.text} (Metadata: {n.metadata})")

print("=== EXERCISE 3 RESULT ===")
retrieve_with_filter("What embedding models are available?", year=2024, topic="embeddings")