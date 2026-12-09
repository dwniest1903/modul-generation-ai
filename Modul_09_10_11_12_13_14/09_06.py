from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Simulasi memuat dokumen (Dokumen mentah dengan metadata)
raw_docs = [
    Document(
        page_content="""LangChain provides a standard interface for interacting with
large language models and related tools. It simplifies the development of
context-aware reasoning applications by combining prompts, models, memory,
and retrieval in composable pipelines. LCEL makes these pipelines
declarative and easy to debug.""",
        metadata={"source": "langchain_docs.txt", "page": 1},
    ),
    Document(
        page_content="""Retrieval-Augmented Generation (RAG) is a pattern that combines
a retriever with a generator. The retriever finds relevant documents from a
knowledge base. Those documents are injected into the generator's context window.
This allows models to answer questions about information they were never trained on.""",
        metadata={"source": "rag_guide.txt", "page": 1},
    ),
]

# 2. Inisialisasi Text Splitter (Pemotong Teks Berdasarkan Karakter)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""],
)

# 3. Potong Dokumen Menjadi Chunk-Chunk Kecil
chunks = splitter.split_documents(raw_docs)

# 4. Tampilkan Hasil Pemotongan
print(f"Original docs: {len(raw_docs)}, Chunks: {len(chunks)}\n")

for i, chunk in enumerate(chunks):
    print(
        f"Chunk {i} ({len(chunk.page_content)} chars) | Source: {chunk.metadata['source']}"
    )
    print(f"Content: {repr(chunk.page_content)}")
    print("-" * 50)