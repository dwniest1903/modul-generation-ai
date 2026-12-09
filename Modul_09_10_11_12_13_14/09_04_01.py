from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

# 1. Inisialisasi Model Qwen 2.5 via Ollama lokal
llm = ChatOllama(
    model="qwen2.5",
    temperature=0.7,
    base_url="http://localhost:11434",
)

# 2. Buat Template Prompt
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Summarise the following text in exactly {sentences} sentences.",
        ),
        ("human", "{text}"),
    ]
)

# 3. Rangkai LCEL Chain: Prompt -> LLM -> Output Parser
chain = prompt | llm | StrOutputParser()

# 4. Jalankan Chain
result = chain.invoke(
    {
        "sentences": 2,
        "text": """LangChain is a framework for developing applications powered by large language models.
 It provides abstractions for prompts, models, memory, and retrieval so developers can
 compose complex AI workflows from simple building blocks without writing boilerplate.""",
    }
)

print(result)