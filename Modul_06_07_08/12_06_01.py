import time
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class ModelBenchmark:

    def __init__(self, model_names: list[str]):
        self.model_names = model_names
        self.models = {}
        self.tokenizers = {}

        for name in model_names:
            print(f"Loading model: {name}...")
            self.tokenizers[name] = AutoTokenizer.from_pretrained(name)
            if self.tokenizers[name].pad_token is None:
                self.tokenizers[name].pad_token = (
                    self.tokenizers[name].eos_token
                )

            self.models[name] = AutoModelForCausalLM.from_pretrained(
                name, torch_dtype=torch.float32
            )
            self.models[name].eval()

    def run_benchmark(self, prompts: list[str]) -> pd.DataFrame:
        results = []

        for prompt in prompts:
            for name in self.model_names:
                tok = self.tokenizers[name]
                mod = self.models[name]

                inputs = tok(prompt, return_tensors="pt")

                t0 = time.perf_counter()
                with torch.no_grad():
                    output_ids = mod.generate(
                        **inputs,
                        max_new_tokens=30,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=tok.eos_token_id,
                    )
                latency = time.perf_counter() - t0

                generated_text = tok.decode(
                    output_ids[0], skip_special_tokens=True
                )
                output_length = len(output_ids[0])

                results.append({
                    "Prompt": prompt[:30] + "...",
                    "Model": name,
                    "Latency (s)": round(latency, 3),
                    "Token Count": output_length,
                })

        return pd.DataFrame(results)


print("=== EXERCISE 1: ModelBenchmark ===")
prompts_list = [
    "Artificial Intelligence is",
    "Python language is suitable for",
    "Vector databases excel at",
    "Large language models can",
    "Data science requires",
    "Machine learning models need",
    "Neural networks consist of",
    "Cloud computing provides",
    "Open source software enables",
    "Software engineering involves",
]

# Menggunakan distilgpt2 dan gpt2 untuk perbandingan ringan
bench = ModelBenchmark(["distilgpt2", "gpt2"])
df_res = bench.run_benchmark(prompts_list)
print("\n--- Benchmark Comparison Table ---")
print(df_res.to_string(index=False))