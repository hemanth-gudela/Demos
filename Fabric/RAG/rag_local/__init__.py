"""
rag_local — Local RAG client for the Fabric Gold SQL Database.
"""

from rag_local.connection import get_connection
from rag_local.generate import generate_answer
from rag_local.search import bm25_rerank, build_search_sql, embed_query, fetch_neighbors, fetch_parents, hybrid_search, load_model, vector_search

GOLD_SERVER        = ""  # e.g. "<workspace>.database.fabric.microsoft.com"
GOLD_DB            = ""  # e.g. "dbgold-<guid>"
GOLD_TABLE         = ""  # e.g. "rag.t_document_chunks"
DEFAULT_EMBED_MODEL = ""  # e.g. "intfloat/multilingual-e5-base"
DEFAULT_LLM_MODEL   = ""  # e.g. "llama3.2"


def run_rag(
    query_text: str,
    top_k: int = 5,
    llm_model: str = DEFAULT_LLM_MODEL,
    embed_model: str = DEFAULT_EMBED_MODEL,
):
    """End-to-end RAG: embed → hybrid search → parent fetch → generate. Returns (results_df, answer)."""
    conn    = get_connection(GOLD_SERVER, GOLD_DB)
    model   = load_model(embed_model)
    vector  = embed_query(query_text, model)
    results = hybrid_search(query_text, vector, top_k, conn, GOLD_TABLE)
    results = fetch_parents(results, conn, GOLD_TABLE)
    results = fetch_neighbors(results, conn, GOLD_TABLE)
    answer  = generate_answer(query_text, results, llm_model)
    return results, answer


def run_rag_comparison(
    query_text: str,
    top_k: int = 5,
    llm_model: str = DEFAULT_LLM_MODEL,
    embed_model: str = DEFAULT_EMBED_MODEL,
    candidate_k: int = 50,
):
    """
    Run both vector-only and hybrid search for side-by-side comparison.
    Answer is generated from hybrid results (higher quality).
    Returns (vector_df, hybrid_df, answer, pipeline_sql, query_vector).

    Single SQL round trip: fetches candidate_k chunks once, then:
      - vector_df  = top_k slice of candidates (best by cosine similarity)
      - hybrid_df  = BM25 + RRF re-ranking of all candidates → top_k
    """
    conn   = get_connection(GOLD_SERVER, GOLD_DB)
    model  = load_model(embed_model)
    vector = embed_query(query_text, model)

    # ONE SQL query — fetch candidate pool (no distance filter, widest net for BM25)
    candidates_df = vector_search(vector, candidate_k, conn, GOLD_TABLE,
                                  distance_threshold=None)

    # Vector results: just the top_k best by cosine (already sorted)
    vector_df = candidates_df.head(top_k).reset_index(drop=True)

    # Hybrid results: BM25 + RRF over the same candidates — no extra SQL needed
    hybrid_df = bm25_rerank(candidates_df, query_text, top_k)
    hybrid_df = fetch_parents(hybrid_df, conn, GOLD_TABLE)
    hybrid_df = fetch_neighbors(hybrid_df, conn, GOLD_TABLE)

    answer       = generate_answer(query_text, hybrid_df, llm_model)
    pipeline_sql = build_search_sql(GOLD_TABLE, top_k=top_k, candidate_k=candidate_k)

    return vector_df, hybrid_df, answer, pipeline_sql, vector
