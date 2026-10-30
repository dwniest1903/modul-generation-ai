from transformers import AutoTokenizer

print("=" * 60)
print("1. ENCODING & DECODING SATU KALIMAT")
print("=" * 60)

# 1. Load Tokenizer untuk model GPT-2
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Set pad_token ke eos_token untuk mengatasi error padding pada GPT-2
tokenizer.pad_token = tokenizer.eos_token

text = "Retrieval-Augmented Generation (RAG) combines search with LLMs."

# Encode teks menjadi Token IDs
tokens = tokenizer.encode(text)
print(f"Token count : {len(tokens)}")
print(f"Token IDs   : {tokens}")

# Decode Token IDs kembali ke teks utuh
decoded = tokenizer.decode(tokens)
print(f"Decoded     : {decoded}")

# Konversi ID menjadi pecahan sub-token string
token_strings = tokenizer.convert_ids_to_tokens(tokens)
print(f"Tokens      : {token_strings}")

print("\n" + "=" * 60)
print("2. BATCH ENCODING (PADDING & TRUNCATION)")
print("=" * 60)

# 2. Batch Encoding beberapa kalimat sekaligus
batch = ["What is RAG?", "Explain vector databases in detail."]
encoded = tokenizer(
    batch,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt",  # Output PyTorch tensors
)

print(f"Batch input_ids shape    : {encoded['input_ids'].shape}")
print(f"Attention mask shape     : {encoded['attention_mask'].shape}")


print("\n" + "=" * 60)
print("3. HELPER FUNCTION HITUNG TOKEN PROMPT")
print("=" * 60)


# 3. Helper function menghitung jumlah token sebelum dikirim ke LLM
def count_tokens(text: str, model: str = "gpt2") -> int:
    tok = AutoTokenizer.from_pretrained(model)
    return len(tok.encode(text))


prompt = "Summarise the following document: " + ("word " * 500)
print(f"Prompt token count: {count_tokens(prompt)}")