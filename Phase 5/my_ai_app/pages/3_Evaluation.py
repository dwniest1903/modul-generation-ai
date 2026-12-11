import json
import streamlit as st
from utils.clients import generate_once

st.set_page_config(page_title="Evaluation", page_icon="📊")
st.title("📊 Quick RAG Judge Evaluation")

question = st.text_input("Question", value="What is the default k value in RRF?")
context = st.text_area(
    "Retrieved Context",
    value="Reciprocal Rank Fusion (RRF) merges lists using 1/(k + rank) with default k=60.",
)
answer = st.text_input("Generated Answer", value="The default constant k in RRF is 60.")

if st.button("Evaluate Response"):
    with st.spinner("Evaluating with local Ollama..."):
        raw = generate_once(
            prompt=f"Context: {context}\nQuestion: {question}\nAnswer: {answer}",
            system_prompt='Score faithfulness (0-1) and relevance (0-1). Return ONLY JSON: {"faithfulness": 0.0, "relevance": 0.0, "reason": "..."}',
            json_mode=True,
        )
        try:
            res = json.loads(raw)
            c1, c2 = st.columns(2)
            c1.metric("Faithfulness", f"{float(res.get('faithfulness', 0)):.2f}")
            c2.metric("Answer Relevance", f"{float(res.get('relevance', 0)):.2f}")
            st.info(res.get("reason", ""))
        except Exception:
            st.code(raw)