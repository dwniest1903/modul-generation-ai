import json
from llama_index.core import Document, VectorStoreIndex, Settings
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

llm = Ollama(model="qwen2.5", base_url="http://localhost:11434", temperature=0, request_timeout=300.0)
Settings.llm = llm
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text", base_url="http://localhost:11434")

# 1. Corpus Data
corpus_docs = [
    Document(text=f"Document {i}: This is sentence {i} discussing topic {i % 3}. Details about LLMs and RAG.")
    for i in range(1, 15)
]

index = VectorStoreIndex.from_documents(corpus_docs)

# 2. Stage 1: Vector Index Retriever (Top 10)
retriever = VectorIndexRetriever(index=index, similarity_top_k=10)

# 3. Stage 2: Two-Stage Re-ranker Pipeline Function
def twostage_rerank_pipeline(question: str) -> list[dict]:
    # Stage 1: Retrieve Top-10 Nodes
    initial_nodes = retriever.retrieve(question)
    print(f"Stage 1 Retrieved: {len(initial_nodes)} nodes.")
    
    # Stage 2: Re-rank using LLM Scoring
    scored_results = []
    
    for node in initial_nodes:
        prompt = f"""Score how relevant the following text chunk is to answering the question on a scale from 0 to 10 (10 = highly relevant, 0 = irrelevant).
Return ONLY a valid JSON object with the key "score" (integer).

Question: {question}
Text Chunk: {node.text}
"""
        try:
            res_text = llm.complete(prompt).text.strip()
            # Bersihkan jika ada format markdown json
            clean_json = res_text.replace("```json", "").replace("```", "").strip()
            score_data = json.loads(clean_json)
            llm_score = int(score_data.get("score", 0))
        except Exception:
            llm_score = 0
            
        scored_results.append({
            "text": node.text,
            "vector_score": node.score,
            "llm_score": llm_score
        })
        
    # Sort by LLM score (descending) & return top 3
    scored_results.sort(key=lambda x: x["llm_score"], reverse=True)
    return scored_results[:3]

# 4. Eksekusi Pipeline
print("=== EXERCISE 4 RESULT ===")
top_3_reranked = twostage_rerank_pipeline("Tell me about topic 1 and RAG details.")

print("\nTop 3 Nodes after LLM Re-Ranking:")
for idx, res in enumerate(top_3_reranked, 1):
    print(f"{idx}. [LLM Score: {res['llm_score']}/10 | Vector Score: {res['vector_score']:.4f}] {res['text']}")