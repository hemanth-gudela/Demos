"""
eval.py — Evaluation utilities for RAG answer quality.

Two metrics per question:
  - Semantic score : cosine similarity between generated and expected answer embeddings.
                     Uses the same multilingual-e5-base model used for document indexing.
                     Range 0–1; higher is better.
  - Source hit     : did any expected source paper appear in the retrieved top-k chunks?
                     Binary ✓ / ✗.
"""

import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# ── Question parsing ───────────────────────────────────────────────────────────

def parse_demo_questions(path: str) -> list[dict]:
    """
    Parse demo_questions.txt into a list of dicts:
        {id, question, expected_answer, source_papers: [arxiv_id, ...]}

    Handles multi-line questions and answers, and multiple source papers per question.
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()

    # Split on Q1. / Q2. etc. at the start of a line
    blocks = re.split(r"(?m)^(?=Q\d+\.)", text)

    questions = []
    for block in blocks:
        q_match = re.match(r"Q(\d+)\.\s+(.*?)(?=\nA:)", block, re.DOTALL)
        a_match = re.search(r"A:\s+(.*?)(?=\[Source:|\Z)", block, re.DOTALL)
        papers  = re.findall(r"arXiv:(\d{4}\.\d{4,5})", block)

        if q_match and a_match:
            questions.append({
                "id":              int(q_match.group(1)),
                "question":        " ".join(q_match.group(2).split()),
                "expected_answer": " ".join(a_match.group(1).split()),
                "source_papers":   papers,
            })

    return sorted(questions, key=lambda x: x["id"])


# ── Scoring ────────────────────────────────────────────────────────────────────

def semantic_score(
    generated: str,
    expected: str,
    model: SentenceTransformer,
) -> float:
    """
    Cosine similarity between generated and expected answer embeddings.
    Both encoded with the 'passage: ' prefix (same convention as document indexing).
    Returns a float in roughly [0, 1]; values >= 0.75 are generally good.
    """
    vecs = model.encode(
        [f"passage: {generated}", f"passage: {expected}"],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return float(np.dot(vecs[0], vecs[1]))


def source_hit(results_df: pd.DataFrame, expected_papers: list[str]) -> bool:
    """
    Returns True if at least one expected source paper appears in the retrieved chunks.
    document_id values are matched as substrings so '2511.10119' matches regardless
    of version suffix or prefix.
    """
    if results_df.empty or not expected_papers:
        return False
    retrieved = " ".join(results_df["document_id"].astype(str).tolist())
    return any(p in retrieved for p in expected_papers)


# ── Results formatting ─────────────────────────────────────────────────────────

def build_results_df(records: list[dict]) -> pd.DataFrame:
    """
    Build a summary DataFrame from a list of per-question eval records.
    Each record: {id, question, vec_score, hyb_score, vec_hit, hyb_hit}
    """
    df = pd.DataFrame(records)
    df["winner"] = df.apply(
        lambda r: (
            "hybrid"  if r["hyb_score"] > r["vec_score"] + 0.02 else
            "vector"  if r["vec_score"] > r["hyb_score"] + 0.02 else
            "tie"
        ),
        axis=1,
    )
    return df


def display_eval_html(results_df: pd.DataFrame) -> None:
    """Render the eval results as a styled HTML table in Jupyter."""
    from IPython.display import HTML, display
    import html as html_lib

    def score_bar(score: float) -> str:
        pct  = int(score * 100)
        color = "#056107" if score >= 0.75 else "#ff6c07" if score >= 0.55 else "#cc1545"
        return (
            f"<div style='display:flex;align-items:center;gap:6px;'>"
            f"<div style='flex:1;height:8px;background:#eee;border-radius:4px;'>"
            f"<div style='width:{pct}%;height:8px;background:{color};border-radius:4px;'></div></div>"
            f"<span style='font-size:0.85em;font-weight:600;color:{color};min-width:36px;'>{score:.3f}</span>"
            f"</div>"
        )

    def hit_badge(hit: bool) -> str:
        if hit:
            return "<span style='color:#056107;font-weight:700;'>✓</span>"
        return "<span style='color:#cc1545;font-weight:700;'>✗</span>"

    def winner_badge(w: str) -> str:
        styles = {
            "hybrid": "background:#e8f5e9;color:#1b5e20;border:1px solid #2e7d32;",
            "vector": "background:#e3f2fd;color:#0d47a1;border:1px solid #1565c0;",
            "tie":    "background:#f5f5f5;color:#555;border:1px solid #bbb;",
        }
        style = styles.get(w, "")
        return (
            f"<span style='padding:2px 8px;border-radius:10px;font-size:0.8em;"
            f"font-weight:700;{style}'>{w}</span>"
        )

    rows_html = ""
    for _, r in results_df.iterrows():
        q_short = html_lib.escape(r["question"][:80]) + ("&hellip;" if len(r["question"]) > 80 else "")
        rows_html += f"""
        <tr>
            <td style='text-align:center;font-weight:700;color:#555;'>Q{int(r['id'])}</td>
            <td style='font-size:0.85em;color:#222;max-width:280px;'>{q_short}</td>
            <td>{score_bar(r['vec_score'])}</td>
            <td>{score_bar(r['hyb_score'])}</td>
            <td style='text-align:center;'>{hit_badge(r['vec_hit'])}</td>
            <td style='text-align:center;'>{hit_badge(r['hyb_hit'])}</td>
            <td style='text-align:center;'>{winner_badge(r['winner'])}</td>
        </tr>"""

    # Summary row
    avg_vec = results_df["vec_score"].mean()
    avg_hyb = results_df["hyb_score"].mean()
    vec_hits = results_df["vec_hit"].sum()
    hyb_hits = results_df["hyb_hit"].sum()
    n = len(results_df)
    hyb_wins = (results_df["winner"] == "hybrid").sum()
    vec_wins = (results_df["winner"] == "vector").sum()
    ties     = (results_df["winner"] == "tie").sum()

    rows_html += f"""
        <tr style='border-top:2px solid #ccc;background:#fafafa;font-weight:700;'>
            <td colspan='2' style='text-align:right;color:#555;font-size:0.85em;padding-right:12px;'>
                Average / Totals &nbsp;
                <span style='font-weight:400;font-size:0.9em;color:#888;'>
                    hybrid wins: {hyb_wins} &nbsp;|&nbsp; vector wins: {vec_wins} &nbsp;|&nbsp; ties: {ties}
                </span>
            </td>
            <td>{score_bar(avg_vec)}</td>
            <td>{score_bar(avg_hyb)}</td>
            <td style='text-align:center;'>{vec_hits}/{n}</td>
            <td style='text-align:center;'>{hyb_hits}/{n}</td>
            <td></td>
        </tr>"""

    html = f"""
    <style>
        .eval-table {{ border-collapse: collapse; width: 100%; font-family: sans-serif; }}
        .eval-table th {{ background: linear-gradient(135deg,#007b24,#004cf2); color: white;
                          padding: 10px 12px; font-size: 0.85em; text-align: left; }}
        .eval-table td {{ padding: 9px 12px; border-bottom: 1px solid #eee; vertical-align: middle; }}
        .eval-table tr:hover td {{ background: #f9f9f9; }}
    </style>
    <table class='eval-table'>
        <thead>
            <tr>
                <th>#</th>
                <th>Question</th>
                <th>Vector score</th>
                <th>Hybrid score</th>
                <th>Vec hit</th>
                <th>Hyb hit</th>
                <th>Winner</th>
            </tr>
        </thead>
        <tbody>{rows_html}</tbody>
    </table>"""

    display(HTML(html))
