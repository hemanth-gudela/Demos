# RAG on Microsoft Fabric

A local Python client for building and evaluating a RAG (Retrieval-Augmented Generation) pipeline against a Microsoft Fabric Gold SQL Database.

## Structure

```
RAG/
├── rag_local/          ← core library
│   ├── __init__.py     ← config + high-level run_rag() functions
│   ├── connection.py   ← Fabric SQL connection
│   ├── search.py       ← vector, BM25, and hybrid search
│   ├── generate.py     ← LLM answer generation (Ollama)
│   ├── eval.py         ← evaluation helpers
│   └── display.py      ← result formatting
├── nb_rag.ipynb        ← end-to-end RAG notebook
├── nb_eval.ipynb       ← evaluation notebook
├── requirements.txt
└── docs/
    └── demo_questions.txt
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure `rag_local/__init__.py`:
   ```python
   GOLD_SERVER         = ""  # e.g. "<workspace>.database.fabric.microsoft.com"
   GOLD_DB             = ""  # e.g. "dbgold-<guid>"
   GOLD_TABLE          = ""  # e.g. "rag.t_document_chunks"
   DEFAULT_EMBED_MODEL = ""  # e.g. "intfloat/multilingual-e5-base"
   DEFAULT_LLM_MODEL   = ""  # e.g. "llama3.2"
   ```

3. Run `nb_rag.ipynb` for the full pipeline, or `nb_eval.ipynb` to evaluate retrieval quality.

## Architecture

The pipeline follows these steps:

1. **Embed** — query is embedded using a HuggingFace sentence transformer
2. **Search** — hybrid search: vector similarity (cosine) + BM25 keyword re-ranking with RRF fusion
3. **Enrich** — parent and neighbour chunks fetched for context
4. **Generate** — answer produced via a local Ollama LLM

See [`Fabric/Resources`](../Resources) for the full architecture presentation and mindmap.
