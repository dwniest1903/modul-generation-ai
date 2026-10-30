import os
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

print("\n=== EXERCISE 4: Full Custom LoRA Fine-Tuning Loop ===")

# 1. Dataset 20 Pasang Q&A
qa_pairs = [
    "Question: What is RAG? Answer: RAG stands for Retrieval-Augmented Generation.",
    "Question: What is Fine-tuning? Answer: Fine-tuning updates model weights on custom datasets.",
    "Question: What is ChromaDB? Answer: ChromaDB is an open-source vector database for embeddings.",
    "Question: What is Weaviate? Answer: Weaviate is a vector database supporting hybrid search.",
    "Question: What is Pinecone? Answer: Pinecone is a fully managed cloud vector database.",
    "Question: What is an Embedding? Answer: An embedding is a numerical vector representation of data.",
    "Question: What is Cosine Similarity? Answer: It measures the angle between two vector directions.",
    "Question: What is HNSW? Answer: HNSW is an efficient graph-based approximate nearest neighbor algorithm.",
    "Question: What is Ollama? Answer: Ollama is a tool to run LLMs locally on CPU or GPU.",
    "Question: What is HuggingFace? Answer: HuggingFace is an open-source hub for AI models.",
    "Question: What is LoRA? Answer: LoRA is a low-rank adaptation method for efficient fine-tuning.",
    "Question: What is PEFT? Answer: PEFT stands for Parameter-Efficient Fine-Tuning.",
    "Question: What is DistilGPT2? Answer: DistilGPT2 is a lightweight distilled version of GPT-2.",
    "Question: What is LangChain? Answer: LangChain is a framework for developing LLM applications.",
    "Question: What is Prompt Engineering? Answer: Design of input text to guide LLM outputs.",
    "Question: What is Quantization? Answer: Reducing model precision to speed up inference.",
    "Question: What is System Prompt? Answer: Initial instruction setting behavior for AI models.",
    "Question: What is Tokenizer? Answer: Converts text strings into numerical token IDs.",
    "Question: What is Context Window? Answer: The maximum token length an LLM can process.",
    "Question: What is Hallucination? Answer: When an LLM generates false information confidently.",
]

model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_name)

# 2. Konfigurasi LoRA
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=32,
    target_modules=["c_attn"],
    lora_dropout=0.05,
    bias="none",
)

peft_model = get_peft_model(model, lora_config)


# 3. Tokenisasi Dataset
def tokenize_fn(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128,
        padding="max_length",
    )


dataset = Dataset.from_dict({"text": qa_pairs})
tokenized_ds = dataset.map(tokenize_fn, batched=True)
tokenized_ds = tokenized_ds.map(lambda x: {"labels": x["input_ids"]})

# 4. Training Arguments
output_dir = "./exercise_lora_output"
adapter_dir = "./exercise_lora_adapter"

training_args = TrainingArguments(
    output_dir=output_dir,
    num_train_epochs=5,
    per_device_train_batch_size=4,
    learning_rate=3e-4,
    fp16=False,
    logging_steps=2,
    save_strategy="no",
    report_to="none",
)

trainer = Trainer(
    model=peft_model,
    args=training_args,
    train_dataset=tokenized_ds,
)

print("Starting LoRA fine-tuning on 20 Q&A pairs...")
trainer.train()

# 5. Simpan Adapter
peft_model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
print(f"LoRA adapter saved to '{adapter_dir}'")

# 6. Verifikasi Inferensi
print("\n--- Inference Verification ---")
base_model = AutoModelForCausalLM.from_pretrained(model_name)
fine_tuned_model = PeftModel.from_pretrained(base_model, adapter_dir)
fine_tuned_model.eval()

test_prompt = "Question: What is ChromaDB? Answer:"
inputs = tokenizer(test_prompt, return_tensors="pt")

with torch.no_grad():
    out = fine_tuned_model.generate(
        **inputs,
        max_new_tokens=25,
        pad_token_id=tokenizer.eos_token_id,
    )

print("Output:")
print(tokenizer.decode(out[0], skip_special_tokens=True))