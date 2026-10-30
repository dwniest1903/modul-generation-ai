from transformers import AutoTokenizer


class TokenBudgetChecker:

    def __init__(self, model_name: str = "gpt2"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def filter_texts(
        self, texts: list[str], max_token_budget: int
    ) -> list[dict]:
        valid_texts = []

        for text in texts:
            tokens = self.tokenizer.encode(text)
            token_count = len(tokens)

            if token_count <= max_token_budget:
                valid_texts.append({
                    "text": text,
                    "token_count": token_count,
                    "status": "PASSED",
                })

        return valid_texts


print("\n=== EXERCISE 2: TokenBudgetChecker ===")
checker = TokenBudgetChecker("gpt2")

corpus = [
    "Short statement.",
    "Retrieval-Augmented Generation bridges internal knowledge with generative AI capabilities seamlessly.",
    "This is a medium length sentence meant for testing token budgets.",
    "A "
    + ("very " * 80)
    + "long sentence that will definitely exceed the token budget limit.",
]

budget = 30
filtered = checker.filter_texts(corpus, max_token_budget=budget)

print(f"Texts passing token budget (Max Budget: {budget}):")
for item in filtered:
    print(f" - [{item['token_count']} tokens] {item['text'][:60]}...")