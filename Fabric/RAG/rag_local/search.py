"""
search.py — Embedding model loading and vector search against Fabric Gold SQL Database.
"""

import json

import pandas as pd
import pyodbc
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

_model: SentenceTransformer | None = None


def load_model(model_path: str = "intfloat/multilingual-e5-base") -> SentenceTransformer:
    """Load and cache the SentenceTransformer model."""
    global _model
    if _model is None:
        _model = SentenceTransformer(model_path)
    return _model


def embed_query(query_text: str, model: SentenceTransformer) -> list[float]:
    """Encode a query string with the required 'query: ' prefix. Returns a list of floats."""
    return model.encode([f"query: {query_text}"], convert_to_numpy=True)[0].tolist()


def vector_search(
    query_vector: list[float],
    top_k: int,
    conn: pyodbc.Connection,
    table: str,
    embed_dim: int = 768,
    distance_threshold: float | None = 0.35,
) -> pd.DataFrame:
    """
    Run server-side cosine VECTOR_DISTANCE search.
    Filters to LEN(section_text) > 200 and optionally distance < distance_threshold.
    Pass distance_threshold=None to disable the filter (used by hybrid_search candidate pool).
    Converts raw distance to similarity (1 - dist) before returning.
    """
    threshold_clause = (
        f"AND VECTOR_DISTANCE('cosine', text_embedding, @q) < {distance_threshold}"
        if distance_threshold is not None else ""
    )
    sql = f"""
DECLARE @q VECTOR({embed_dim}) = CAST(CAST(? AS NVARCHAR(MAX)) AS VECTOR({embed_dim}));
SELECT TOP (?)
     document_id
    ,pdf_url
    ,section_id
    ,section_title
    ,section_heading
    ,section_number
    ,section_parent_id
    ,section_number_parent
    ,section_level
    ,section_order
    ,section_type
    ,section_text
    ,section_start_page
    ,section_end_page
    ,VECTOR_DISTANCE('cosine', text_embedding, @q) AS similarity_score
FROM {table}
WHERE LEN(section_text) > 200
  AND LOWER(COALESCE(section_type,  '')) != 'references'
  AND LOWER(COALESCE(section_title, '')) NOT LIKE '%reference%'
  AND LOWER(COALESCE(section_title, '')) NOT LIKE '%bibliography%'
{threshold_clause}
ORDER BY similarity_score ASC
"""
    cursor = conn.cursor()
    cursor.execute(sql, json.dumps(query_vector), top_k)
    rows = cursor.fetchall()
    cols = [d[0] for d in cursor.description]
    df = pd.DataFrame.from_records(rows, columns=cols)
    df["similarity_score"] = 1 - df["similarity_score"]
    return df


def build_search_sql(table: str, embed_dim: int = 768, candidate_k: int = 50, top_k: int = 5) -> str:
    """Return a human-readable description of the hybrid search pipeline for display in the notebook."""
    return f"""\
-- ① Vector search leg  (Fabric SQL Database)
DECLARE @q VECTOR({embed_dim}) = CAST(CAST(@query_json AS NVARCHAR(MAX)) AS VECTOR({embed_dim}));

SELECT TOP ({candidate_k})
    section_id, section_title, section_text, ...
    VECTOR_DISTANCE('cosine', text_embedding, @q) AS similarity_score
FROM {table}
WHERE LEN(section_text) > 200
  AND LOWER(COALESCE(section_title, '')) NOT LIKE '%reference%'
  AND LOWER(COALESCE(section_title, '')) NOT LIKE '%bibliography%'
ORDER BY similarity_score ASC;          -- best {candidate_k} semantic matches

-- ② BM25 keyword leg  (Python — rank_bm25)
-- tokenised_corpus = [chunk.lower().split() for chunk in {candidate_k}_candidates]
-- bm25_scores      = BM25Okapi(tokenised_corpus).get_scores(query.lower().split())
-- bm25_ranks       = rank(bm25_scores, ascending=False)

-- ③ Reciprocal Rank Fusion
-- rrf_score = 1 / (60 + vec_rank) + 1 / (60 + bm25_rank)
-- ORDER BY rrf_score DESC, LIMIT {top_k}"""


def bm25_rerank(candidates_df: pd.DataFrame, query_text: str, top_k: int) -> pd.DataFrame:
    """
    BM25 + RRF re-ranking over a pre-fetched candidate DataFrame.

    Accepts the output of vector_search() (already sorted by cosine similarity, best first),
    scores every row with BM25, fuses with the vector rank via RRF, and returns the top_k rows.

    Separated from hybrid_search so that run_rag_comparison can fetch candidates once
    and reuse them for both vector_df (head slice) and hybrid_df (BM25+RRF), avoiding
    a second SQL round trip.

    RRF formula:  rrf_score = 1/(60 + vec_rank) + 1/(60 + bm25_rank)
    Maximum possible value ≈ 0.0328 (ranked #1 in both legs).
    """
    if candidates_df.empty:
        return candidates_df.assign(rrf_score=[])

    # ── BM25 leg ──────────────────────────────────────────────────────────────
    corpus_texts    = candidates_df["section_text"].fillna("").tolist()
    tokenized       = [t.lower().split() for t in corpus_texts]
    bm25_scores     = BM25Okapi(tokenized).get_scores(query_text.lower().split())

    bm25_ranks = (
        pd.Series(bm25_scores)
        .rank(ascending=False, method="first")
        .astype(int)
        .tolist()
    )

    # ── RRF fusion ────────────────────────────────────────────────────────────
    rrf_scores = [
        1.0 / (60.0 + vec_rank) + 1.0 / (60.0 + bm25_rank)
        for vec_rank, bm25_rank in enumerate(bm25_ranks, start=1)
    ]

    return (
        candidates_df.copy()
        .assign(rrf_score=rrf_scores)
        .drop(columns=["similarity_score"], errors="ignore")
        .sort_values("rrf_score", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )


def hybrid_search(
    query_text: str,
    query_vector: list[float],
    top_k: int,
    conn: pyodbc.Connection,
    table: str,
    embed_dim: int = 768,
    candidate_k: int = 50,
) -> pd.DataFrame:
    """
    Hybrid search via Reciprocal Rank Fusion (RRF).

    Fetches candidate_k chunks from SQL via vector search (no distance filter so BM25
    can surface keyword-relevant chunks that sit outside the tight semantic neighbourhood),
    then delegates to bm25_rerank() for the Python-side keyword leg and fusion.

    Use run_rag_comparison() when you need both vector_df and hybrid_df — it fetches
    candidates once and reuses them, avoiding a redundant SQL round trip.
    """
    candidates_df = vector_search(query_vector, candidate_k, conn, table, embed_dim,
                                  distance_threshold=None)
    return bm25_rerank(candidates_df, query_text, top_k)


def fetch_neighbors(results_df: pd.DataFrame, conn: pyodbc.Connection, table: str) -> pd.DataFrame:
    """
    Fetch immediately preceding and following chunks (by section_order within the same document_id).
    Adds prev_title, prev_text, next_title, next_text columns to a copy of results_df.
    Uses a single batched OR query to avoid N×2 round trips.
    """
    df = results_df.copy()
    for col in ("prev_title", "prev_text", "next_title", "next_text"):
        df[col] = None

    if df.empty:
        return df

    # Build a single query with OR clauses for all prev/next lookups
    clauses = []
    params = []
    for _, row in df.iterrows():
        doc_id = row["document_id"]
        order  = row["section_order"]
        if pd.notna(order):
            order = int(order)
            clauses.append("(document_id = ? AND section_order = ?)")
            params.extend([doc_id, order - 1])
            clauses.append("(document_id = ? AND section_order = ?)")
            params.extend([doc_id, order + 1])

    if not clauses:
        return df

    sql = (
        f"SELECT document_id, section_order, section_title, section_text "
        f"FROM {table} WHERE {' OR '.join(clauses)}"
    )
    cursor = conn.cursor()
    cursor.execute(sql, *params)
    neighbor_map: dict[tuple, dict] = {}
    for nr in cursor.fetchall():
        neighbor_map[(nr.document_id, int(nr.section_order))] = {
            "title": nr.section_title,
            "text": nr.section_text,
        }

    for idx, row in df.iterrows():
        if pd.isna(row["section_order"]):
            continue
        order = int(row["section_order"])
        doc_id = row["document_id"]
        prev = neighbor_map.get((doc_id, order - 1))
        nxt  = neighbor_map.get((doc_id, order + 1))
        if prev:
            df.at[idx, "prev_title"] = prev["title"]
            df.at[idx, "prev_text"]  = prev["text"]
        if nxt:
            df.at[idx, "next_title"] = nxt["title"]
            df.at[idx, "next_text"]  = nxt["text"]

    return df


def fetch_parents(results_df: pd.DataFrame, conn: pyodbc.Connection, table: str) -> pd.DataFrame:
    """
    Fetch parent chunks for each row in results_df (by section_parent_id).
    Adds parent_title and parent_text columns to a copy of results_df and returns it.
    """
    df = results_df.copy()
    parent_ids = df["section_parent_id"].dropna().unique().tolist()
    parent_map: dict = {}

    if parent_ids:
        placeholders = ",".join(["?" for _ in parent_ids])
        cursor = conn.cursor()
        cursor.execute(
            f"SELECT section_id, section_title, section_text FROM {table} WHERE section_id IN ({placeholders})",
            *parent_ids,
        )
        for pr in cursor.fetchall():
            parent_map[pr.section_id] = {"title": pr.section_title, "text": pr.section_text}

    df["parent_title"] = df["section_parent_id"].map(
        lambda pid: parent_map.get(pid, {}).get("title")
    )
    df["parent_text"] = df["section_parent_id"].map(
        lambda pid: parent_map.get(pid, {}).get("text")
    )
    return df
