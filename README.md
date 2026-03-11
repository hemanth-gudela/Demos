# Demos

A collection of demo projects and code samples.

## 📁 Structure

```
Demos/
└── Fabric/
    ├── RAG/          ← RAG pipeline demo (local Python client for Fabric)
    └── Resources/    ← Reference materials (PDF, mindmap, visualisations)
```

---

## Fabric / RAG

A local Python client for building and evaluating a RAG (Retrieval-Augmented Generation) pipeline against a Microsoft Fabric Gold SQL Database.

**Structure:**
- `rag_local/` — core library (connection, embedding, search, generation, evaluation, display)
- `nb_rag.ipynb` — end-to-end RAG notebook
- `nb_eval.ipynb` — evaluation notebook
- `docs/` — demo questions and test prompts

**Setup:**
1. Install dependencies: `pip install -r requirements.txt`
2. Set your connection config in `rag_local/__init__.py`:
   - `GOLD_SERVER` — your Fabric SQL endpoint
   - `GOLD_DB` — your Gold database name/ID
   - `GOLD_TABLE` — the chunk table (e.g. `rag.t_document_chunks`)
   - `DEFAULT_EMBED_MODEL` — HuggingFace embedding model
   - `DEFAULT_LLM_MODEL` — local Ollama model name
3. Run `nb_rag.ipynb` to test the pipeline

## Fabric / Resources

Reference materials for the RAG on Fabric demo:
- `RAG_in_Fabric.pdf` — presentation deck
- `embedding_3d_playground.html` — interactive 3D embedding visualisation
- `rag_implementation_mindmap.md` — full RAG pipeline mindmap (markmap format)

#### Viewing the Mindmap

**Option 1 — VS Code Extension (recommended):**
1. Install the [Markmap](https://marketplace.visualstudio.com/items?itemName=gera2ld.markmap-vscode) extension
2. Open `rag_implementation_mindmap.md`
3. Click the markmap icon in the top-right toolbar (or run `Markmap: Open as markmap`)
4. Interactive mindmap renders in a side panel — collapsible, zoomable

**Option 2 — Markmap Live (browser, no install):**
1. Go to [markmap.js.org/repl](https://markmap.js.org/repl)
2. Paste the contents of `rag_implementation_mindmap.md`
3. Mindmap renders instantly on the right
