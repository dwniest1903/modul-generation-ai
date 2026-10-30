import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

print("=" * 60)
print("LOCAL INFERENCE WITH AutoModelForCausalLM (DistilGPT-2)")
print("=" * 60)

# 1. Load model & tokenizer
model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,  # float16 untuk GPU, float32 untuk CPU
)

# 2. Set mode evaluasi (nonaktifkan dropout/batchnorm layer)
model.eval()

# 3. Tokenisasi prompt
prompt = "The key advantage of local LLMs is"
inputs = tokenizer(prompt, return_tensors="pt")

# 4. Generate teks tanpa menghitung gradien (efisiensi memori)
with torch.no_grad():
    output_ids = model.generate(
        inputs["input_ids"],
        max_new_tokens=40,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )

# 5. Decode output token IDs kembali menjadi teks
generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)

print("\nPrompt:")
print(prompt)
print("\nGenerated Text:")
print(generated.strip())