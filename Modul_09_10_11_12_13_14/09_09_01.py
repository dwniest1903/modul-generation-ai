import json
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama

# 1. Inisialisasi Model
llm = ChatOllama(model="qwen2.5", temperature=0.7, base_url="http://localhost:11434")

# 2. Prompt 1: Ekstraksi 3 Fakta Utama
facts_prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract exactly 3 key facts from the text. Return them numbered 1, 2, 3."),
    ("human", "{document}")
])
facts_chain = facts_prompt | llm | StrOutputParser()

# 3. Prompt 2: Buat Kuis & Format sebagai JSON List
quiz_prompt = ChatPromptTemplate.from_messages([
    ("system", 'Generate 1 quiz question for each of the provided 3 facts. Return ONLY a valid JSON list of strings containing the 3 questions, like: ["Question 1?", "Question 2?", "Question 3?"]'),
    ("human", "Facts:\n{facts}")
])
quiz_chain = quiz_prompt | llm | JsonOutputParser()

# 4. Gabungkan menjadi Full LCEL Chain
full_chain = (
    {"facts": facts_chain}
    | quiz_chain
)

# 5. Eksekusi
raw_text = """
Python was created by Guido van Rossum and released in 1991.
It emphasizes code readability with its notable use of significant whitespace.
Python 3.0 was released in 2008 and was a major revision of the language that was not completely backward-compatible.
"""

questions_list = full_chain.invoke({"document": raw_text})

print("=== EXERCISE 1 RESULT ===")
print("Type:", type(questions_list))
print("Questions:", questions_list)