import json
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings

# 1. Setup Vectorstore RAG
docs = [
    Document(page_content="RAG stands for Retrieval-Augmented Generation. It connects LLMs to external knowledge bases."),
    Document(page_content="Fine-tuning bakes knowledge into model weights. RAG retrieves knowledge at inference time.")
]

embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url="http://localhost:11434")
vectorstore = Chroma.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

llm = ChatOllama(model="qwen2.5", temperature=0, base_url="http://localhost:11434")

# 2. RAG Generator Chain
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer the question using ONLY the provided context.\nContext:\n{context}"),
    ("human", "{question}")
])
def format_docs(docs): return "\n\n".join(d.page_content for d in docs)

# 3. Evaluator Chain (Scoring 0 - 10)
eval_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an AI evaluator. Score how grounded the provided answer is against the context on a scale from 0 to 10 (10 = fully supported by context, 0 = completely fabricated or unrelated).
Return ONLY a valid JSON object with keys "score" (integer) and "reason" (string).
Example: {{"score": 9, "reason": "The answer directly uses details from the context."}}"""),
    ("human", "Context:\n{context}\n\nAnswer:\n{answer}")
])
eval_chain = eval_prompt | llm | JsonOutputParser()

# 4. Pipeline Utama yang Mengembalikan Answer & Score
def rag_with_quality_filter(question: str) -> dict:
    retrieved_docs = retriever.invoke(question)
    context_str = format_docs(retrieved_docs)
    
    # Generate Answer
    answer = (rag_prompt | llm | StrOutputParser()).invoke({
        "context": context_str,
        "question": question
    })
    
    # Generate Score
    eval_result = eval_chain.invoke({
        "context": context_str,
        "answer": answer
    })
    
    return {
        "question": question,
        "answer": answer,
        "groundedness_score": eval_result.get("score"),
        "reason": eval_result.get("reason")
    }

# 5. Eksekusi Pengujian
print("=== EXERCISE 4 RESULT ===")
res1 = rag_with_quality_filter("What does RAG stand for?")
print(json.dumps(res1, indent=2))

print("\n" + "-"*40 + "\n")

res2 = rag_with_quality_filter("What is the capital of Indonesia?")
print(json.dumps(res2, indent=2))