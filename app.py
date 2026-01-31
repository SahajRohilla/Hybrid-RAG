import streamlit as st

# ✅ MUST be the first Streamlit command
st.set_page_config(page_title="Hybrid RAG", layout="wide")

import time

# ✅ Import AFTER set_page_config
from rag_core import (
    dense_retrieve,
    bm25_retrieve,
    rrf_fusion,
    generate_rag_answer
)

st.title("🔍 Hybrid RAG System")

query = st.text_input("Enter your question")

if query:
    start = time.time()

    dense = dense_retrieve(query)
    sparse = bm25_retrieve(query)
    rrf = rrf_fusion(dense, sparse)

    answer, _ = generate_rag_answer(query, rrf)

    st.subheader("Answer")
    st.write(answer)

    st.caption(f"⏱ Response Time: {time.time() - start:.2f} seconds")

    st.subheader("Top Retrieved Chunks (RRF)")
    for i, (cid, score) in enumerate(rrf[:5], start=1):
        st.write(f"{i}. {cid} | RRF Score: {score:.4f}")
