from llama_index.core import Document, Settings, SummaryIndex
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

# 1. Konfigurasi Settings Global dengan Timeout Lebih Panjang (300 detik / 5 menit)
Settings.llm = Ollama(
    model="qwen2.5",
    base_url="http://localhost:11434",
    temperature=0.1,
    request_timeout=300.0,  # Dinaikkan agar Ollama punya cukup waktu merespons
)

Settings.embed_model = OllamaEmbedding(
    model_name="nomic-embed-text",
    base_url="http://localhost:11434",
)

# 2. Simulasi Dokumen Panjang Terbagi Beberapa Bagian
sections = [
    Document(
        text="Introduction: This report analyses the performance of five LLMs on coding, reasoning, and language tasks."
    ),
    Document(
        text="Section 1 - Coding: Claude Sonnet 4.5 scored highest on HumanEval with 94.2%. GPT-4o followed at 90.1%."
    ),
    Document(
        text="Section 2 - Reasoning: GPT-4o led on GSM8K with 97.1%. Claude Sonnet 4.5 achieved 96.8%."
    ),
    Document(
        text="Section 3 - Language: Both models performed similarly on MMLU, within 1% of each other."
    ),
    Document(
        text="Conclusion: For coding tasks, prefer Claude Sonnet 4.5. For balanced performance, GPT-4o is the safer choice."
    ),
]

# 3. Build SummaryIndex
index = SummaryIndex.from_documents(sections)

# 4. Gunakan response_mode="tree_summarize" agar pemrosesan ringkasan efisien dan cepat
query_engine = index.as_query_engine(response_mode="tree_summarize")

# 5. Eksekusi Query
response = query_engine.query("Which model should I use for a coding project?")

# 6. Tampilkan Hasil
print("=== RESPONSE FROM SUMMARY INDEX ===")
print(response)