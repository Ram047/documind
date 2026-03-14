"""
Answer generation using retrieved context (RAG pattern).
Supports OpenAI GPT or a local echo fallback for offline demos.
"""

import os
import logging
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")


def _build_prompt(question: str, chunks: List[Dict]) -> str:
    context_blocks = []
    for i, chunk in enumerate(chunks):
        context_blocks.append(
            f"[Source {i+1}: {chunk['source_file']}, chunk #{chunk['chunk_index']}]\n"
            f"{chunk['text']}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    return f"""You are a helpful assistant answering questions strictly based on the provided context.
If the answer cannot be found in the context, say "I don't have enough information in the uploaded documents to answer this."

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


def generate_answer(question: str, chunks: List[Dict]) -> str:
    """Generate a grounded answer from retrieved chunks."""
    if not chunks:
        return "No relevant documents found. Please upload a document first."

    prompt = _build_prompt(question, chunks)

    if LLM_PROVIDER == "openai" and OPENAI_API_KEY:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    else:
        # ── Offline fallback: extract best-matching sentence ──
        # Useful for demos without an API key
        logger.warning("No LLM configured — using extractive fallback.")
        best = max(chunks, key=lambda c: c["similarity"])
        return (
            f"[Extractive answer from '{best['source_file']}']\n\n"
            f"{best['text']}\n\n"
            f"(Similarity score: {best['similarity']})"
        )