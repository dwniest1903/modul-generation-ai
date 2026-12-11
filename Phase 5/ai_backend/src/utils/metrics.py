from prometheus_client import Counter

LLM_TOKENS_TOTAL = Counter(
    "llm_tokens_total",
    "Total LLM tokens processed across chat and RAG endpoints",
    ["model", "token_type"],
)
