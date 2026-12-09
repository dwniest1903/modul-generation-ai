from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama

# 1. Inisialisasi Model Qwen 2.5 via Ollama lokal
llm = ChatOllama(
    model="qwen2.5",
    temperature=0.7,
    base_url="http://localhost:11434",
)

parser = StrOutputParser()

# 2. Template Prompt untuk Mode Coding dan Mode Penjelasan (Prose)
code_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a Python expert. Provide a complete, working code example.",
        ),
        ("human", "{input}"),
    ]
)

prose_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a clear technical writer. Explain conceptually.",
        ),
        ("human", "{input}"),
    ]
)

# 3. Buat Dua Chain Berbeda
code_chain = code_prompt | llm | parser
prose_chain = prose_prompt | llm | parser


# 4. Fungsi Routing Berdasarkan Kata Kunci Input
def route(input_dict: dict) -> str:
    """Route to code or prose chain based on the question."""
    q = input_dict["input"].lower()
    if any(
        w in q
        for w in ["write", "code", "implement", "example", "function", "buat"]
    ):
        return "code"
    return "prose"


def run_routed(input_dict: dict) -> str:
    choice = route(input_dict)
    if choice == "code":
        return code_chain.invoke(input_dict)
    return prose_prompt.invoke(input_dict)


# 5. Bungkus Fungsi Routing ke dalam RunnableLambda
router_chain = RunnableLambda(run_routed)

# 6. Eksekusi Pengujian
print("=== TES ROUTING 1 (Mengarahkan ke CODE CHAIN) ===")
print(
    router_chain.invoke({"input": "Write a function to chunk text with overlap."})
)

print("\n" + "=" * 50 + "\n")

print("=== TES ROUTING 2 (Mengarahkan ke PROSE CHAIN) ===")
print(router_chain.invoke({"input": "What is attention in transformers?"}))