import json
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# 1. Hubungkan ke server Ollama lokal
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# 2. Skema Tool
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_model_info",
            "description": "Returns context window and pricing for a given LLM.",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_name": {
                        "type": "string",
                        "description": "Model identifier, e.g. 'gpt-4o' or 'claude-sonnet-4-5'.",
                    }
                },
                "required": ["model_name"],
            },
        },
    }
]


# 3. Fungsi lokal Python
def get_model_info(model_name: str) -> dict:
    db = {
        "gpt-4o": {"context_k": 128, "cost_input": 2.50},
        "claude-sonnet-4-5": {"context_k": 200, "cost_input": 3.00},
    }
    return db.get(model_name, {"error": "unknown model"})


# 4. Inisialisasi percakapan dengan System Prompt
messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant. Always respond in Indonesian. Always use the provided tools to lookup model specifications.",
    },
    {"role": "user", "content": "What is gpt-4o's context window?"},
]

# 5. Panggil API pertama dengan tool_choice="auto"
response = client.chat.completions.create(
    model="qwen2.5", tools=tools, tool_choice="auto", messages=messages
)

# 6. Eksekusi tool jika dipanggil
if response.choices[0].finish_reason == "tool_calls":
    tool_call = response.choices[0].message.tool_calls[0]
    name = tool_call.function.name
    args = json.loads(tool_call.function.arguments)
    result = get_model_info(**args)

    print(f"Tool dipanggil: {name}({args})")
    print(f"Hasil Tool: {result}")

    # Tambahkan respon assistant dan data dari tool ke riwayat pesan
    messages.append(response.choices[0].message)
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(result),
        }
    )

    # Panggil API kedua untuk memproses jawaban akhir
    final = client.chat.completions.create(model="qwen2.5", messages=messages)

    print("\nJawaban Akhir:")
    print(final.choices[0].message.content)
else:
    print("\nJawaban Tanpa Tool:")
    print(response.choices[0].message.content)