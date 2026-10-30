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

print("=" * 60)
print("1. LOAD BASE MODEL & TOKENIZER")
print("=" * 60)

model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_name)

print("\n" + "=" * 60)
print("2. CONFIGURE LORA (PARAMETER-EFFICIENT FINE-TUNING)")
print("=" * 60)

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,  # rank - makin tinggi makin banyak parameter yang dilatih
    lora_alpha=32,  # scaling factor (biasanya 2x hingga 4x dari r)
    target_modules=["c_attn"],  # layer target untuk distilgpt2
    lora_dropout=0.1,
    bias="none",
)

peft_model = get_peft_model(model, lora_config)
peft_model.print_trainable_parameters()

print("\n" + "=" * 60)
print("3. PREPARE DATASET")
print("=" * 60)

training_examples = [
    "Question: What is RAG? Answer: RAG stands for Retrieval-Augmented Generation.",
    "Question: What is fine-tuning? Answer: Fine-tuning trains a pre-trained model on new data.",
    "Question: What is an embedding? Answer: An embedding is a dense vector representing text meaning.",
    "Question: What is a vector database? Answer: A vector database stores embeddings for similarity search.",
    "Question: What is LangChain? Answer: LangChain is a framework for building LLM applications.",
]


def tokenize(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128,
        padding="max_length",
    )


dataset = Dataset.from_dict({"text": training_examples})
tokenized = dataset.map(tokenize, batched=True)
tokenized = tokenized.map(lambda x: {"labels": x["input_ids"]})

print("\n" + "=" * 60)
print("4. SET TRAINING ARGUMENTS & TRAIN")
print("=" * 60)

output_dir = "./lora_output"
adapter_dir = "./lora_adapter"

training_args = TrainingArguments(
    output_dir=output_dir,
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    fp16=False,  # False untuk CPU; True jika pakai GPU CUDA
    logging_steps=1,
    save_strategy="epoch",
    report_to="none",  # Nonaktifkan wandb/tensorboard
)

trainer = Trainer(
    model=peft_model,
    args=training_args,
    train_dataset=tokenized,
)

trainer.train()

print("\n" + "=" * 60)
print("5. SAVE LORA ADAPTER ONLY")
print("=" * 60)

peft_model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
print(f"LoRA adapter berhasil disimpan di '{adapter_dir}'")

print("\n" + "=" * 60)
print("6. LOAD ADAPTER & INFERENCE TEST")
print("=" * 60)

# Muat kembali base model dan gabungkan dengan adapter LoRA yang baru dilatih
base = AutoModelForCausalLM.from_pretrained(model_name)
merged = PeftModel.from_pretrained(base, adapter_dir)
merged.eval()

inputs = tokenizer("Question: What is RAG? Answer:", return_tensors="pt")

with torch.no_grad():
    out = merged.generate(
        **inputs,
        max_new_tokens=30,
        pad_token_id=tokenizer.eos_token_id,
    )

print("\nHasil Generasi:")
print(tokenizer.decode(out[0], skip_special_tokens=True))