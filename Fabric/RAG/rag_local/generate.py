"""
generate.py — Context building and answer generation via local Ollama.
"""

import re

import ollama
import pandas as pd


def _strip_heading(text: str) -> str:
    """Remove the leading markdown heading line from section text."""
    return re.sub(r"^#{1,6}\s+.+\n\n?", "", text).strip()


def build_context(results_df: pd.DataFrame) -> str:
    """
    Build a context string from search results.
    Each chunk block includes (where available):
      - prev neighbor snippet (200 chars)
      - parent section snippet (400 chars)
      - the matched chunk (full text)
      - next neighbor snippet (200 chars)
    """
    context_parts = []
    for _, row in results_df.iterrows():
        parts = []

        prev_text = row.get("prev_text")
        if prev_text and pd.notna(prev_text):
            snippet = _strip_heading(str(prev_text))[:200]
            parts.append(f"[prev: {row.get('prev_title', '')}]\n{snippet}")

        parent_text = row.get("parent_text")
        if parent_text and pd.notna(parent_text):
            snippet = _strip_heading(str(parent_text))[:400]
            parts.append(f"[context: {row['parent_title']}]\n{snippet}")

        parts.append(f"[{row['document_id']} / {row['section_title']}]\n{_strip_heading(row['section_text'])}")

        next_text = row.get("next_text")
        if next_text and pd.notna(next_text):
            snippet = _strip_heading(str(next_text))[:200]
            parts.append(f"[next: {row.get('next_title', '')}]\n{snippet}")

        context_parts.append("\n\n".join(parts))
    return "\n\n---\n\n".join(context_parts)


def generate_answer(
    query_text: str,
    results_df: pd.DataFrame,
    ollama_model: str = "llama3.2",
) -> str:
    """
    Generate a RAG answer by building context from results_df and calling Ollama.
    Returns the answer string.
    """
    context = build_context(results_df)
    response = ollama.chat(
        model=ollama_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a research assistant. Answer the user's question based on the "
                    "provided document excerpts. Be concise and factual. Synthesise the answer "
                    "directly from the excerpts — do not say you cannot find the information "
                    "unless the excerpts are completely unrelated to the question. "
                    "Always respond in the same language as the question."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {query_text}\n\nDocument excerpts:\n{context}",
            },
        ],
    )
    return response["message"]["content"].strip()
