from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_ollama import ChatOllama

# 1. Inisialisasi Model Qwen 2.5 via Ollama lokal
llm = ChatOllama(
    model="qwen2.5",
    temperature=0.7,
    base_url="http://localhost:11434",
)

# 2. Buat Template Prompt untuk Summary dan Keywords
summarise_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Summarise this in one sentence."),
        ("human", "{text}"),
    ]
)

keywords_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Extract 3 keywords from this text. Return them comma-separated.",
        ),
        ("human", "{text}"),
    ]
)

parser = StrOutputParser()

# 3. Jalankan Dua Chain Secara Paralel menggunakan RunnableParallel
parallel_chain = RunnableParallel(
    summary=summarise_prompt | llm | parser,
    keywords=keywords_prompt | llm | parser,
)

# 4. Eksekusi Chain dengan Input Teks
result = parallel_chain.invoke(
    {
        "text": "Retrieval-Augmented Generation (RAG) improves LLM answers by fetching relevant documents at inference time."
    }
)

# 5. Tampilkan Hasil
print("Summary :", result["summary"])
print("Keywords:", result["keywords"])