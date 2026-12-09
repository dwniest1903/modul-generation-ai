from llama_index.core import Document, VectorStoreIndex, SummaryIndex, Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

Settings.llm = Ollama(model="qwen2.5", base_url="http://localhost:11434", temperature=0.1, request_timeout=300.0)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text", base_url="http://localhost:11434")

# 1. Corpus 10 Paragraf
paragraphs = [
    Document(text="Paragraph 1: AI research began in the 1950s with Alan Turing and John McCarthy."),
    Document(text="Paragraph 2: Neural networks draw inspiration from biological neurons in the human brain."),
    Document(text="Paragraph 3: Deep learning became popular around 2012 due to GPU acceleration and ImageNet."),
    Document(text="Paragraph 4: Transformers were introduced in 2017 in the famous paper 'Attention Is All You Need'."),
    Document(text="Paragraph 5: BERT introduced bidirectional encoder representations for language understanding in 2018."),
    Document(text="Paragraph 6: GPT-3 was released in 2020, demonstrating strong few-shot learning capabilities."),
    Document(text="Paragraph 7: Modern LLMs use RLHF (Reinforcement Learning from Human Feedback) to align with human intent."),
    Document(text="Paragraph 8: Vector databases allow fast similarity search over high-dimensional embeddings."),
    Document(text="Paragraph 9: Quantization reduces model memory footprint by storing weights in lower precision like INT8 or INT4."),
    Document(text="Paragraph 10: Overall, AI evolution moved from rule-based systems to deep learning and large foundation models.")
]

# 2. Build Kedua Index
vector_index = VectorStoreIndex.from_documents(paragraphs)
summary_index = SummaryIndex.from_documents(paragraphs)

vector_engine = vector_index.as_query_engine(similarity_top_k=2)
summary_engine = summary_index.as_query_engine(response_mode="tree_summarize")

# 3. 5 Pertanyaan Pengujian
questions = [
    "In what year was the Transformer architecture introduced?",  # Specific Fact
    "Which model introduced bidirectional encoder representations?", # Specific Fact
    "How does Quantization help AI models?",                       # Specific Fact
    "Summarize the main historical evolution of AI from the text.",  # Document-wide
    "What are the key technical breakthroughs mentioned overall?"   # Document-wide
]

print("=== EXERCISE 2 RESULT ===")
for i, q in enumerate(questions, 1):
    print(f"\nQ{i}: {q}")
    print(f"[VectorStoreIndex]: {str(vector_engine.query(q)).strip()[:150]}...")
    print(f"[SummaryIndex]    : {str(summary_engine.query(q)).strip()[:150]}...")
    print("-" * 60)