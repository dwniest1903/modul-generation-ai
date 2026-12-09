from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    pipeline,
)

print("=" * 60)
print("1. TEXT CLASSIFICATION (SENTIMENT ANALYSIS)")
print("=" * 60)

classifier = pipeline(
    task="text-classification",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    device=-1,  # -1 = CPU; 0 = GPU
)

texts = [
    "This LLM API is incredibly fast and easy to use.",
    "The documentation is confusing and the latency is terrible.",
    "The model works fine for most tasks.",
]

results = classifier(texts)
for text, result in zip(texts, results):
    print(f"[{result['label']} | {result['score']:.3f}] {text[:60]}")

print("\n" + "=" * 60)
print("2. NAMED ENTITY RECOGNITION (NER)")
print("=" * 60)

ner = pipeline(
    task="ner",
    model="dbmdz/bert-large-cased-finetuned-conll03-english",
    aggregation_strategy="simple",
    device=-1,
)

ner_text = (
    "Anthropic was founded in San Francisco by Dario Amodei and Daniela Amodei."
)
entities = ner(ner_text)
for ent in entities:
    print(f"{ent['word']!r:25s} → {ent['entity_group']} ({ent['score']:.3f})")

print("\n" + "=" * 60)
print("3. TEXT GENERATION (DistilGPT-2)")
print("=" * 60)

generator = pipeline(
    task="text-generation",
    model="distilgpt2",
    device=-1,
)

outputs = generator(
    "The future of AI agents is",
    max_new_tokens=50,
    num_return_sequences=2,
    temperature=0.8,
    do_sample=True,
    pad_token_id=50256,  # Suppress warning untuk GPT-2
)

for i, seq in enumerate(outputs):
    print(f"Sequence {i+1}:\n{seq['generated_text']}\n" + "-" * 30)

print("\n" + "=" * 60)
print("4. TEXT SUMMARIZATION (BART-Large-CNN via AutoModel)")
print("=" * 60)

model_name = "facebook/bart-large-cnn"

# Inisialisasi Tokenizer & Model secara eksplisit (Aman dari deprecation pipeline)
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

article = """
Large language models have fundamentally changed how software is built.
Developers now reach for AI APIs as naturally as they reach for database clients.
The shift from rule-based systems to neural language models has accelerated
since the release of GPT-3 in 2020, and the pace has only increased with
instruction-tuned models like ChatGPT, Claude, and Gemini. These models can
write code, explain concepts, extract information, and reason through complex
problems - tasks that previously required specialised rule-based systems or
significant human effort.
"""

# Tokenisasi input
inputs = tokenizer(
    article, return_tensors="pt", max_length=1024, truncation=True
)

# Generate summary
summary_ids = model.generate(
    inputs["input_ids"],
    max_length=60,
    min_length=20,
    num_beams=4,
    early_stopping=True,
)

# Decode hasil dari token ke teks
summary_text = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

print("Summary Text:")
print(summary_text)