from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

llm = ChatOllama(model="qwen2.5", temperature=0.3, base_url="http://localhost:11434")
parser = StrOutputParser()

# 1. Map Chain (Merangkum per chunk)
map_prompt = ChatPromptTemplate.from_messages([
    ("system", "Summarise the following text chunk concisely:"),
    ("human", "{text}")
])
map_chain = map_prompt | llm | parser

# 2. Reduce Chain (Merangkum gabungan rangkuman)
reduce_prompt = ChatPromptTemplate.from_messages([
    ("system", "Consolidate the following summaries into a single cohesive final summary:"),
    ("human", "{summaries}")
])
reduce_chain = reduce_prompt | llm | parser

# 3. Fungsi Map-Reduce Pipeline
def map_reduce_summarise(long_document: str) -> str:
    # Split Teks
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_text(long_document)
    print(f"Document split into {len(chunks)} chunks.")
    
    # MAP Step: Rangkum setiap chunk
    chunk_summaries = []
    for i, chunk in enumerate(chunks):
        summary = map_chain.invoke({"text": chunk})
        chunk_summaries.append(summary)
        print(f"- Chunk {i+1} summarised.")
        
    # REDUCE Step: Gabungkan seluruh rangkuman
    combined_summaries = "\n\n".join(chunk_summaries)
    final_summary = reduce_chain.invoke({"summaries": combined_summaries})
    
    return final_summary

# 4. Eksekusi
long_text = """
Artificial Intelligence (AI) is transforming industries across the globe. From healthcare to finance, machine learning models are automating tasks and discovering insights that were previously impossible to detect. 
In healthcare, AI assists in diagnostic imaging, drug discovery, and personalized medicine. Algorithms can analyze medical images faster and sometimes more accurately than human radiologists.
In finance, automated algorithms manage portfolios, detect fraudulent transactions, and assess credit risk in real time. 
However, the rapid growth of AI also brings ethical concerns. Issues such as algorithmic bias, data privacy, and potential job displacement need careful regulation and governance to ensure AI benefits society as a whole.
"""

print("=== EXERCISE 3 RESULT ===")
final_output = map_reduce_summarise(long_text)
print("\nFinal Cohesive Summary:")
print(final_output)