import streamlit as st

st.set_page_config(
    page_title="Local AI Suite",
    page_icon="🚀",
    layout="wide",
)

st.title("🚀 Local GenAI Multi-Page Application")
st.markdown(
    """
Selamat datang di aplikasi **Multi-Page Streamlit** yang berjalan 100% lokal dengan **Ollama** dan **ChromaDB**.
Pilih halaman di menu sebelah kiri:

- **1_Chat**: Percakapan langsung dengan model lokal (`qwen2.5:1.5b`) beserta *streaming* respons.
- **2_RAG**: Unggah dokumen `.txt` / `.md` dan tanya jawab berbasis konteks dokumen.
- **3_Evaluation**: Uji metrik evaluasi RAG (*Faithfulness* & *Answer Relevance*) secara instan.
"""
)