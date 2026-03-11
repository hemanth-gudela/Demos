"""
display.py — HTML rendering of RAG vector search results.
"""

import re

import markdown as md_lib
import pandas as pd
from IPython.display import HTML, display

_ARXIV_RE = re.compile(r"^\d{4}\.\d{4,5}$")


def strip_heading(text: str) -> str:
    """Remove the leading markdown heading line from section text."""
    return re.sub(r"^#{1,6}\s+.+\n\n?", "", text).strip()


def _strip_markdown(text: str) -> str:
    """Strip common markdown formatting characters for plain-text display in chunk cards."""
    text = re.sub(r"\*{1,3}(.+?)\*{1,3}", r"\1", text)   # **bold**, *italic*, ***both***
    text = re.sub(r"_{1,2}(.+?)_{1,2}", r"\1", text)      # _italic_, __bold__
    text = re.sub(r"`+(.+?)`+", r"\1", text)               # `code`
    text = re.sub(r"!?\[([^\]]*)\]\([^\)]*\)", r"\1", text)  # [links](url), ![img](url)
    text = re.sub(r"^\s*[-*+•·]\s+", "", text, flags=re.MULTILINE)  # bullet list markers (ASCII + unicode)
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)  # numbered list markers
    text = re.sub(r"\n{3,}", "\n\n", text)                 # collapse excess blank lines
    return text.strip()


def _score_color(score: float) -> str:
    if score >= 0.80:
        return "#056107"
    if score >= 0.70:
        return "#ff6c07"
    return "#cc1545"


def _section_type_badge(section_type) -> str:
    if not section_type or pd.isna(section_type):
        return ""
    colors = {
        "toc":       ("#0066cc", "#e6f0ff"),
        "heuristic": ("#7b3f00", "#fff3e0"),
        "split":     ("#4a0080", "#f3e5f5"),
    }
    fg, bg = colors.get(str(section_type).lower(), ("#333", "#eee"))
    label = "continued" if str(section_type).lower() == "split" else str(section_type)
    tooltip = "Large section broken into smaller retrieval chunks" if str(section_type).lower() == "split" else ""
    return (
        f"<span style='background:{bg};color:{fg};border:1px solid {fg};"
        f"border-radius:4px;padding:1px 6px;font-size:0.75em;font-weight:600;"
        f"margin-left:6px;vertical-align:middle;' title='{tooltip}'>{label}</span>"
    )


def _looks_like_title(text: str) -> bool:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'/\-]*", text)
    if not 2 <= len(words) <= 14:
        return False

    allowed_lower = {
        "a", "an", "and", "as", "at", "by", "for", "from", "in", "of",
        "on", "or", "the", "to", "with", "without", "under", "over",
    }
    good = 0
    for word in words:
        if word.lower() in allowed_lower or word[0].isupper() or word.isupper() or any(ch.isdigit() for ch in word):
            good += 1
    return (good / len(words)) >= 0.8


def _derive_display_title(section_title: str, section_text: str, section_heading: str | None = None) -> str:
    heading_line = str(section_heading or "").strip()
    if not heading_line:
        heading_line = str(section_text or "").split("\n", 1)[0].strip()
    heading_match = re.match(r"^#{1,6}\s+(.+?)\s*$", heading_line)
    if heading_match:
        return heading_match.group(1).strip()

    body = strip_heading(str(section_text or "")).strip()
    if not body:
        return str(section_title)

    first_block = re.split(r"\n\s*\n", body, maxsplit=1)[0].strip()

    heading_match = re.match(r"^#{1,6}\s+(.+?)\s*$", first_block)
    if heading_match:
        return heading_match.group(1).strip()

    bold_match = re.match(r"^(?:\*\*|__)([^\n]{3,140}?)(?:\*\*|__)\s*$", first_block)
    if bold_match:
        return bold_match.group(1).strip().rstrip(".:;!?")

    first_sentence = re.split(r"(?<=[.?!])\s+", first_block, maxsplit=1)[0].strip().rstrip(".:;!?")
    if len(first_sentence) <= 120 and _looks_like_title(first_sentence):
        return first_sentence

    if str(section_title).endswith(" (continued)"):
        return str(section_title).removesuffix(" (continued)")

    return str(section_title)


def _doc_id_html(doc_id: str, pdf_url: str | None = None) -> str:
    """Render doc_id as a hyperlink. Uses pdf_url if available, else constructs arXiv URL as fallback."""
    import html as html_lib
    url = None
    if pdf_url and str(pdf_url).startswith("http"):
        url = str(pdf_url)
    elif _ARXIV_RE.match(doc_id):
        url = f"https://arxiv.org/abs/{doc_id}"
    if url:
        return f"<a href='{url}' target='_blank'>{html_lib.escape(doc_id)}</a>"
    return html_lib.escape(doc_id)


_SHARED_CSS = """
    <style>
        .rag-header { background: linear-gradient(135deg, #007b24 0%, #004cf2 100%); color: white;
                      padding: 20px 24px; border-radius: 10px; margin-bottom: 20px; }
        .rag-header h2 { margin: 0 0 6px 0; font-size: 1.4em; }
        .rag-header p  { margin: 2px 0; font-size: 0.95em; opacity: 0.92; }
        .ai-answer { background: #e8f5e9; border: 2px solid #2e7d32; border-radius: 10px;
                     padding: 18px 20px; margin-bottom: 24px; }
        .ai-answer h3 { color: #1b5e20; margin: 0 0 10px 0; font-size: 1.1em; }
        .ai-answer .answer-body { line-height: 1.7; color: #1a1a1a; }
        .sql-block { background: #1e1e2e; border-radius: 8px; margin-bottom: 20px; overflow: hidden; }
        .sql-block summary { cursor: pointer; padding: 10px 16px; color: #a6e3a1; font-size: 0.85em;
                             font-weight: 600; font-family: monospace; list-style: none; }
        .sql-block summary::before { content: "▶ "; }
        .sql-block[open] summary::before { content: "▼ "; }
        .sql-block pre { margin: 0; padding: 14px 18px; color: #cdd6f4; font-size: 0.82em;
                         line-height: 1.6; overflow-x: auto; font-family: 'Fira Code', monospace; }
        .chunk-card { border: 1px solid #d0dce8; border-radius: 10px; margin: 8px 0;
                      background: #fff; box-shadow: 0 1px 4px rgba(0,0,0,0.06); overflow: hidden;
                      height: 100%; box-sizing: border-box; }
        .chunk-card-header { display: flex; align-items: center; justify-content: space-between;
                              padding: 8px 14px; color: white; }
        .vec-header  { background: linear-gradient(135deg, #f97316 0%, #ea580c 100%); }
        .hyb-header  { background: linear-gradient(135deg, #10b981 0%, #0284c7 100%); }
        .chunk-rank  { font-size: 1em; font-weight: 700; }
        .score-badge { padding: 3px 10px; border-radius: 20px; font-size: 0.8em;
                       font-weight: 700; color: white; }
        .chunk-card-body { padding: 10px 14px; }
        .breadcrumb  { font-size: 0.75em; color: #888; margin-bottom: 4px; }
        .breadcrumb span { color: #555; }
        .section-title { font-size: 0.95em; font-weight: 700; color: #007b24; margin: 0 0 6px 0; }
        .meta-row { display: flex; flex-wrap: wrap; gap: 10px; font-size: 0.75em;
                    color: #666; margin-bottom: 8px; }
        .meta-item strong { color: #444; }
        .parent-context { background: #fffde7; border-left: 4px solid #f9a825; padding: 6px 10px;
                          margin-bottom: 8px; border-radius: 0 6px 6px 0; font-size: 0.82em; color: #555; }
        .parent-context .parent-label { font-size: 0.72em; font-weight: 700; color: #f57f17;
                                        text-transform: uppercase; letter-spacing: 0.05em;
                                        margin-bottom: 2px; }
        .chunk-text { background: #f0f8ff; border-left: 4px solid #007ba8; padding: 8px 12px;
                      border-radius: 0 6px 6px 0; font-size: 0.84em; line-height: 1.6;
                      color: #222; white-space: pre-wrap; }
        details.chunk-details summary { cursor: pointer; color: #007ba8; font-size: 0.82em;
                                        font-weight: 600; padding: 4px 0; }
        details.chunk-details[open] summary { margin-bottom: 4px; }
        .order-tag { font-size: 0.72em; color: #999; margin-top: 6px; text-align: right; }
        .col-header { font-size: 1em; font-weight: 700; padding: 8px 4px 12px 4px;
                      text-align: center; border-bottom: 2px solid; margin-bottom: 12px; }
        .vec-col-header { color: #ea580c; border-color: #ea580c; }
        .hyb-col-header { color: #059669; border-color: #059669; }
    </style>
"""


def _chunk_card_html(row, rank: int, score_label: str, header_class: str) -> str:
    """Render a single chunk card. Used by both display functions."""
    import html as html_lib
    score     = row.get("rrf_score") if "rrf_score" in row.index else row.get("similarity_score", 0.0)
    sc_color  = _score_color(float(score))
    type_badge = _section_type_badge(row.get("section_type"))
    display_title = _derive_display_title(
        row.get("section_title", ""),
        row.get("section_text", ""),
        row.get("section_heading"),
    )

    parent_num = row.get("section_number_parent")
    this_num   = row.get("section_number")
    if parent_num and pd.notna(parent_num):
        breadcrumb = (f"<div class='breadcrumb'><span>{html_lib.escape(str(parent_num))}</span>"
                      f" &rsaquo; <span>{html_lib.escape(str(this_num))}</span></div>")
    elif this_num and pd.notna(this_num):
        breadcrumb = f"<div class='breadcrumb'><span>{html_lib.escape(str(this_num))}</span></div>"
    else:
        breadcrumb = ""

    parent_html = ""
    if row.get("parent_text") and pd.notna(row["parent_text"]):
        snippet    = html_lib.escape(_strip_markdown(strip_heading(str(row["parent_text"])))[:250])
        ptitle     = html_lib.escape(str(row.get("parent_title") or "Parent section"))
        ellipsis   = "&hellip;" if len(str(row["parent_text"])) > 250 else ""
        parent_html = (f"<div class='parent-context'>"
                       f"<div class='parent-label'>&#x21B1; {ptitle}</div>"
                       f"{snippet}{ellipsis}</div>")

    chunk_body    = _strip_markdown(strip_heading(str(row["section_text"])))
    chunk_preview = html_lib.escape(chunk_body[:180])
    chunk_full    = html_lib.escape(chunk_body)
    if len(chunk_body) > 180:
        chunk_html = (f"<details class='chunk-details'>"
                      f"<summary>{chunk_preview}&hellip;</summary>"
                      f"<div class='chunk-text'>{chunk_full}</div></details>")
    else:
        chunk_html = f"<div class='chunk-text'>{chunk_full}</div>"

    order_val  = row.get("section_order")
    order_tag  = (f"<div class='order-tag'>section order: {int(order_val)}</div>"
                  if pd.notna(order_val) else "")

    return f"""
    <div class='chunk-card'>
        <div class='chunk-card-header {header_class}'>
            <span class='chunk-rank'>#{rank}</span>
            <span class='score-badge' style='background:{sc_color};'>{score_label} {float(score):.5f}</span>
        </div>
        <div class='chunk-card-body'>
            {breadcrumb}
            <div class='section-title'>{html_lib.escape(display_title)}{type_badge}</div>
            <div class='meta-row'>
                <span class='meta-item'><strong>Doc:</strong> {_doc_id_html(str(row['document_id']), row.get('pdf_url'))}</span>
                <span class='meta-item'><strong>Level:</strong> {row['section_level']}</span>
                <span class='meta-item'><strong>Pages:</strong> {row['section_start_page']}&ndash;{row['section_end_page']}</span>
            </div>
            {parent_html}
            {chunk_html}
            {order_tag}
        </div>
    </div>"""


def display_results_html(
    results_df: pd.DataFrame,
    query_text: str,
    top_k: int,
    rag_answer: str | None = None,
    ollama_model: str = "llama3.2",
    pipeline_sql: str | None = None,
) -> None:
    """Render hybrid search results as styled HTML with optional collapsible SQL block."""
    import html as html_lib

    html = _SHARED_CSS + f"""
    <div class='rag-header'>
        <h2>&#x1F50D; Hybrid Search Results</h2>
        <p><strong>Query:</strong> {html_lib.escape(query_text)}</p>
        <p>Top {top_k} results &mdash; semantic + keyword (RRF) &mdash; Fabric Gold SQL Database</p>
    </div>
    """

    if pipeline_sql:
        html += f"""
    <details class='sql-block'>
        <summary>Show search pipeline SQL + BM25</summary>
        <pre>{html_lib.escape(pipeline_sql)}</pre>
    </details>"""

    if rag_answer:
        answer_html = md_lib.markdown(rag_answer)
        html += f"""
    <div class='ai-answer'>
        <h3>&#x1F916; AI Answer ({html_lib.escape(ollama_model)})</h3>
        <div class='answer-body'>{answer_html}</div>
    </div>"""

    for rank, (_, row) in enumerate(results_df.iterrows(), 1):
        html += _chunk_card_html(row, rank, "rrf", "hyb-header")

    display(HTML(html))


def display_comparison_html(
    vector_df: pd.DataFrame,
    hybrid_df: pd.DataFrame,
    query_text: str,
    top_k: int,
    rag_answer: str | None = None,
    ollama_model: str = "llama3.2",
    pipeline_sql: str | None = None,
) -> None:
    """
    Side-by-side comparison: vector-only results (left) vs hybrid RRF results (right).
    AI answer (from hybrid) and optional SQL block span the full width above the columns.
    """
    import html as html_lib

    html = _SHARED_CSS + f"""
    <div class='rag-header'>
        <h2>&#x1F50D; Search Results — Vector vs Hybrid (RRF)</h2>
        <p><strong>Query:</strong> {html_lib.escape(query_text)}</p>
        <p>Top {top_k} &mdash; Fabric Gold SQL Database</p>
    </div>"""

    if pipeline_sql:
        html += f"""
    <details class='sql-block'>
        <summary>Show search pipeline SQL + BM25</summary>
        <pre>{html_lib.escape(pipeline_sql)}</pre>
    </details>"""

    if rag_answer:
        answer_html = md_lib.markdown(rag_answer)
        html += f"""
    <div class='ai-answer'>
        <h3>&#x1F916; AI Answer ({html_lib.escape(ollama_model)}) &mdash; from hybrid results</h3>
        <div class='answer-body'>{answer_html}</div>
    </div>"""

    # ── Side-by-side columns, paired by rank so matching cards align ─────────
    vec_rows = [
        _chunk_card_html(row, rank, "sim", "vec-header")
        for rank, (_, row) in enumerate(vector_df.iterrows(), 1)
    ]
    hyb_rows = [
        _chunk_card_html(row, rank, "rrf", "hyb-header")
        for rank, (_, row) in enumerate(hybrid_df.iterrows(), 1)
    ]

    # Column headers
    html += f"""
    <div style='display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:4px;'>
        <div class='col-header vec-col-header'>&#x1F9ED; Vector Only (cosine)</div>
        <div class='col-header hyb-col-header'>&#x26A1; Hybrid (RRF)</div>
    </div>"""

    # One grid row per rank — both cards in the same row stretch to equal height
    n = max(len(vec_rows), len(hyb_rows))
    for i in range(n):
        left  = vec_rows[i] if i < len(vec_rows) else "<div></div>"
        right = hyb_rows[i] if i < len(hyb_rows) else "<div></div>"
        html += f"""
    <div style='display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:0;'>
        <div style='display:flex; flex-direction:column;'>{left}</div>
        <div style='display:flex; flex-direction:column;'>{right}</div>
    </div>"""

    display(HTML(html))


# ── Notebook display helpers ───────────────────────────────────────────────────

def _embedding_html(query_text: str, query_vector: list, embed_model: str) -> str:
    """Return the embedding card as an HTML string (not displayed)."""
    import numpy as np

    sample    = [round(v, 6) for v in query_vector[:10]]
    dims      = len(query_vector)
    vec_norm  = round(float(np.linalg.norm(query_vector)), 6)
    vec_min   = round(float(np.min(query_vector)), 6)
    vec_max   = round(float(np.max(query_vector)), 6)
    vec_mean  = round(float(np.mean(query_vector)), 6)

    sample_html = "".join(
        f"<span style='color:#c792ea'>{v}</span><span style='color:#585b70'>, </span>"
        for v in sample
    ).rstrip(", ")

    return f"""
<div style='font-family:monospace;background:#1e1e2e;border-radius:10px;padding:20px;color:#cdd6f4;margin:8px 0;'>
  <div style='font-size:0.72em;color:#6c7086;letter-spacing:0.1em;margin-bottom:8px;'>QUERY TEXT</div>
  <div style='font-size:1.05em;color:#89dceb;font-weight:600;margin-bottom:18px;'>&ldquo;{query_text}&rdquo;</div>
  <div style='font-size:0.72em;color:#6c7086;letter-spacing:0.1em;margin-bottom:8px;'>
    EMBEDDING &mdash; {dims} dimensions &nbsp;&bull;&nbsp; {embed_model}
  </div>
  <div style='background:#181825;border-radius:6px;padding:12px;font-size:0.83em;line-height:2;margin-bottom:14px;'>
    <span style='color:#585b70;'>[ </span>{sample_html}<span style='color:#585b70;'> , &hellip; +{dims - 10} more ]</span>
  </div>
  <div style='display:grid;grid-template-columns:repeat(4,1fr);gap:10px;'>
    <div style='background:#181825;border-radius:6px;padding:10px;text-align:center;'>
      <div style='font-size:0.68em;color:#6c7086;margin-bottom:4px;'>DIMENSIONS</div>
      <div style='font-size:1.15em;color:#a6e3a1;font-weight:700;'>{dims}</div>
    </div>
    <div style='background:#181825;border-radius:6px;padding:10px;text-align:center;'>
      <div style='font-size:0.68em;color:#6c7086;margin-bottom:4px;'>L2 NORM</div>
      <div style='font-size:1.15em;color:#a6e3a1;font-weight:700;'>{vec_norm}</div>
    </div>
    <div style='background:#181825;border-radius:6px;padding:10px;text-align:center;'>
      <div style='font-size:0.68em;color:#6c7086;margin-bottom:4px;'>MIN / MAX</div>
      <div style='font-size:1.15em;color:#a6e3a1;font-weight:700;'>{vec_min} / {vec_max}</div>
    </div>
    <div style='background:#181825;border-radius:6px;padding:10px;text-align:center;'>
      <div style='font-size:0.68em;color:#6c7086;margin-bottom:4px;'>MEAN</div>
      <div style='font-size:1.15em;color:#a6e3a1;font-weight:700;'>{vec_mean}</div>
    </div>
  </div>
</div>"""


def _sql_html(sql: str, table: str = "") -> str:
    """Return the syntax-highlighted SQL block as an HTML string (not displayed)."""
    from pygments import highlight
    from pygments.lexers import SqlLexer
    from pygments.formatters import HtmlFormatter

    formatter   = HtmlFormatter(style="monokai", noclasses=True, nowrap=True)
    highlighted = highlight(sql, SqlLexer(), formatter)
    highlighted = re.sub(r"^<div[^>]*>|</div>$", "", highlighted.strip())
    subtitle    = f"Fabric SQL Database &nbsp;&bull;&nbsp; {table}" if table else "Fabric SQL Database"

    return f"""
<div style='font-family:monospace;background:#1e1e2e;border-radius:10px;padding:20px;margin:8px 0;'>
  <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;'>
    <span style='font-size:0.72em;color:#6c7086;letter-spacing:0.1em;'>LIVE SQL &mdash; {subtitle}</span>
    <span style='font-size:0.72em;background:#313244;color:#89b4fa;padding:3px 10px;border-radius:12px;'>T-SQL</span>
  </div>
  <pre style='margin:0;background:#272822;border-radius:6px;padding:16px;font-size:0.83em;
              line-height:1.75;overflow-x:auto;white-space:pre-wrap;'>{highlighted}</pre>
</div>"""


def display_query_embedding_html(query_text: str, query_vector: list, embed_model: str) -> None:
    """Render the embedding card directly (kept for standalone use)."""
    display(HTML(_embedding_html(query_text, query_vector, embed_model)))


def display_sql_html(sql: str, table: str = "") -> None:
    """Render the SQL block directly (kept for standalone use)."""
    display(HTML(_sql_html(sql, table)))


def _collapsible_block(uid: str, label: str, content_html: str) -> str:
    """Render a JS-toggled collapsible block that works in VS Code's Jupyter renderer."""
    return f"""
<div style='margin-bottom:8px;'>
  <button onclick="
    var el = document.getElementById('{uid}');
    var arrow = document.getElementById('{uid}-arrow');
    if (el.style.display === 'none') {{
      el.style.display = 'block';
      arrow.textContent = '▼';
    }} else {{
      el.style.display = 'none';
      arrow.textContent = '▶';
    }}"
    style='cursor:pointer;font-size:0.85em;color:#a6e3a1;font-family:monospace;
           padding:6px 14px;background:#1e1e2e;border:1px solid #313244;border-radius:6px;
           width:100%;text-align:left;'>
    <span id='{uid}-arrow'>▶</span>&nbsp;&nbsp;{label}
  </button>
  <div id='{uid}' style='display:none;'>{content_html}</div>
</div>"""


def display_pipeline_html(
    query_text: str,
    query_vector: list,
    embed_model: str,
    pipeline_sql: str,
    gold_table: str,
    vector_df: "pd.DataFrame",
    hybrid_df: "pd.DataFrame",
    top_k: int,
    rag_answer: str | None = None,
    ollama_model: str = "llama3.2",
) -> None:
    """
    Full pipeline display: collapsible embedding + SQL blocks, then side-by-side results.
    Everything rendered in a single HTML output block.
    """
    import html as html_lib

    embed_block = _embedding_html(query_text, query_vector, embed_model)
    sql_block   = _sql_html(pipeline_sql, gold_table)

    collapsibles = (
        _collapsible_block("rag-embed", "Query embedding", embed_block)
        + _collapsible_block("rag-sql",   "SQL query",       sql_block)
    )

    # ── AI answer ─────────────────────────────────────────────────────────────
    answer_html = ""
    if rag_answer:
        answer_html = f"""
    <div class='ai-answer'>
        <h3>&#x1F916; AI Answer ({html_lib.escape(ollama_model)}) &mdash; from hybrid results</h3>
        <div class='answer-body'>{md_lib.markdown(rag_answer)}</div>
    </div>"""

    # ── Chunk cards ───────────────────────────────────────────────────────────
    vec_rows = [
        _chunk_card_html(row, rank, "sim", "vec-header")
        for rank, (_, row) in enumerate(vector_df.iterrows(), 1)
    ]
    hyb_rows = [
        _chunk_card_html(row, rank, "rrf", "hyb-header")
        for rank, (_, row) in enumerate(hybrid_df.iterrows(), 1)
    ]

    col_headers = f"""
    <div style='display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:4px;'>
        <div class='col-header vec-col-header'>&#x1F9ED; Vector Only (cosine)</div>
        <div class='col-header hyb-col-header'>&#x26A1; Hybrid (RRF)</div>
    </div>"""

    n = max(len(vec_rows), len(hyb_rows))
    card_rows = ""
    for i in range(n):
        left  = vec_rows[i] if i < len(vec_rows) else "<div></div>"
        right = hyb_rows[i] if i < len(hyb_rows) else "<div></div>"
        card_rows += f"""
    <div style='display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:0;'>
        <div style='display:flex;flex-direction:column;'>{left}</div>
        <div style='display:flex;flex-direction:column;'>{right}</div>
    </div>"""

    header = f"""
    <div class='rag-header'>
        <h2>&#x1F50D; Search Results &mdash; Vector vs Hybrid (RRF)</h2>
        <p><strong>Query:</strong> {html_lib.escape(query_text)}</p>
        <p>Top {top_k} &mdash; Fabric Gold SQL Database</p>
    </div>"""

    full_html = _SHARED_CSS + header + collapsibles + answer_html + col_headers + card_rows
    display(HTML(full_html))
