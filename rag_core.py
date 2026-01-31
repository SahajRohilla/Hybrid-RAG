# rag_core.py
# Core logic for Hybrid RAG System
# This file is imported by app.py

import json
import numpy as np
import faiss
import streamlit as st

from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize
from transformers import pipeline
from collections import defaultdict

# -------------------------------------------------
# 1. LOAD DATA (CACHED)
# -------------------------------------------------

@st.cache_resource
def load_chunks():
    """
    Load preprocessed and chunked Wikipedia corpus.
    Cached to avoid reloading on every Streamlit rerun.
    """
    with open("corpus_chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    return chunks


# -------------------------------------------------
# 2. DENSE RETRIEVAL (FAISS + SentenceTransformer)
# -------------------------------------------------

@st.cache_resource
def load_dense_components(chunks):
    """
    Load sentence embedding model and build FAISS index.
    This is expensive, so we cache it.
    """
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    texts = [c["text"] for c in chunks]
    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(np.array(embeddings))

    return embedding_model, index


def dense_retrieve(query, top_k=10):
    """
    Dense semantic retrieval using FAISS.
    """
    query_embedding = embedding_model.encode(
        [query],
        normalize_embeddings=True
    )

    scores, indices = faiss_index.search(query_embedding, top_k)

    results = []
    for rank, idx in enumerate(indices[0]):
        results.append({
            "chunk_id": all_chunks[idx]["chunk_id"],
            "text": all_chunks[idx]["text"],
            "title": all_chunks[idx]["title"],
            "url": all_chunks[idx]["url"],
            "score": float(scores[0][rank]),
            "rank": rank + 1
        })
    return results


# -------------------------------------------------
# 3. SPARSE RETRIEVAL (BM25)
# -------------------------------------------------

@st.cache_resource
def load_bm25(chunks):
    """
    Build BM25 index over tokenized chunks.
    Cached for efficiency.
    """
    tokenized_corpus = [
        word_tokenize(chunk["text"].lower())
        for chunk in chunks
    ]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25


def bm25_retrieve(query, top_k=10):
    """
    Sparse keyword-based retrieval using BM25.
    """
    query_tokens = word_tokenize(query.lower())
    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    results = []
    for rank, idx in enumerate(ranked_indices):
        results.append({
            "chunk_id": all_chunks[idx]["chunk_id"],
            "text": all_chunks[idx]["text"],
            "title": all_chunks[idx]["title"],
            "url": all_chunks[idx]["url"],
            "score": float(scores[idx]),
            "rank": rank + 1
        })
    return results


# -------------------------------------------------
# 4. RECIPROCAL RANK FUSION (RRF)
# -------------------------------------------------

def rrf_fusion(dense_results, sparse_results, k=60):
    """
    Combine dense and sparse rankings using Reciprocal Rank Fusion.
    """
    rrf_scores = defaultdict(float)

    for r in dense_results:
        rrf_scores[r["chunk_id"]] += 1 / (k + r["rank"])

    for r in sparse_results:
        rrf_scores[r["chunk_id"]] += 1 / (k + r["rank"])

    fused_results = sorted(
        rrf_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return fused_results


# -------------------------------------------------
# 5. RESPONSE GENERATION (RAG)
# -------------------------------------------------

@st.cache_resource
def load_generator():
    """
    Load open-source LLM for answer generation.
    Cached to avoid repeated loading.
    """
    return pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_length=256
    )


def generate_rag_answer(query, rrf_results, top_n=5):
    """
    Generate final answer using top-N RRF-ranked chunks as context.
    """
    context_chunks = []

    for chunk_id, _ in rrf_results[:top_n]:
        chunk = next(c for c in all_chunks if c["chunk_id"] == chunk_id)
        context_chunks.append(chunk["text"])

    context_text = "\n\n".join(context_chunks)

    prompt = f"""
Answer the question using ONLY the context below.
If the answer is not present in the context, say "I don't know".

Context:
{context_text}

Question:
{query}
"""

    output = generator(prompt)
    return output[0]["generated_text"], context_chunks


# -------------------------------------------------
# 6. INITIALIZE EVERYTHING (ONCE)
# -------------------------------------------------

all_chunks = load_chunks()
embedding_model, faiss_index = load_dense_components(all_chunks)
bm25 = load_bm25(all_chunks)
generator = load_generator()
