import chromadb
from src.services.llm import embed_texts

_client = chromadb.Client()
_collection = _client.get_or_create_collection(name="fastapi_rag", metadata={"hnsw:space": "cosine"})

async def index_document(doc_id: str, text: str) -> int:
    embeddings = await embed_texts([text])
    _collection.upsert(ids=[doc_id], documents=[text], embeddings=embeddings)
    return _collection.count()

async def retrieve_context(query: str, top_k: int = 3) -> list[str]:
    if _collection.count() == 0:
        return []
    q_emb = (await embed_texts([query]))[0]
    res = _collection.query(query_embeddings=[q_emb], n_results=min(top_k, _collection.count()), include=["documents"])
    return res["documents"][0]
