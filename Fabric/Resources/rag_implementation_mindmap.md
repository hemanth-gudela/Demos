---
markmap:
  colorFreezeLevel: 3
  maxWidth: 280
  initialExpandLevel: 3
---

# 🏗️ RAG Pipeline

## Step 1 · 📄 Documents

### Sources
- External
  - Public Web sites
  - Research portals 
  - Vendor docs and blogs
- Internal M365
  - SharePoint sites
  - OneDrive folders
  - Teams files
- Internal Enterprise
  - Confluence
  - Jira or ServiceNow attachments
  - Network file shares
- Data Exports
  - CRM or ERP exports
  - CSV or XLSX report drops
- Manual Uploads
  - User uploaded files to landing folder

### Types
- Word documents (`.docx`)
- PDFs (native + scanned)
- Presentations (`.pptx`)
- Spreadsheets (`.xlsx`, `.csv`)
- Web pages / Markdown (`.html`, `.md`)
- Images / scanned docs (`.png`, `.jpg`, `.tiff`) -> OCR required

## Step 2 · ✂️ Chunking

### Strategies

#### ❌ Fixed-Length
- 🟢 Simple to implement
- 🟢 Fast and predictable chunk size
- 🔴 Cuts mid-sentence
- 🔴 Destroys table and list coherence
- 🔴 Weak semantic boundaries

#### ⚠️ Page-Based
- 🟢 Natural boundaries
- 🟢 Easy to cite page numbers
- 🔴 Pages vary widely in length
- 🔴 Often mixes unrelated topics

#### ✅ Section-Based ⭐ Our Choice
- 🟢 Heuristic heading fallback
- 🟢 Semantically coherent chunks
- 🔴 More complex to implement
- 🔴 Needs fallback logic for poor PDFs
- 🔴 Requires splitting oversized sections (400-token max)

#### Advanced
- Semantic chunking (LangChain)
- Sliding window with overlap
- Agentic chunking (LLM-assisted)

### Libraries

#### ✅ pymupdf4llm
- 🟢 Pure Python; installs on Fabric
- 🟢 Outputs Markdown with structure
- 🟢 Simple install: `pip install pymupdf4llm`

#### ❌ Unstructured.io
- 🟢 Strong document parsing in rich environments
- 🔴 Needs libmagic, poppler, and tesseract
- 🔴 Operational overhead in Fabric runtime

#### ❌ Docling (IBM)
- 🟢 Good extraction quality for complex docs
- 🔴 Torch-heavy with large model downloads
- 🔴 Slower setup and heavier dependencies

#### ⚠️ markitdown (Microsoft)
- 🟢 Best for DOCX and HTML conversion
- 🟢 Lightweight for text-centric files
- 🔴 Not ideal for PDF structure extraction

## Step 3 · 🧠 Embeddings

### Models

#### OpenAI (Commercial)
##### Model variants
- text-embedding-3-small · 1536D · $0.02/1M tokens
- text-embedding-3-large · 3072D · $0.13/1M tokens

##### Trade-offs
- 🟢 State-of-the-art quality
- 🟢 No model hosting infra needed
- 🔴 Data leaves tenant
- 🔴 Subject to rate limits
- 🔴 Ongoing usage cost

#### Open-Source / HuggingFace ⭐ Our Choice
##### Model variants
- **intfloat/multilingual-e5-base**
  - 768 dimensions · ~278 MB · Fabric-compatible
  - `passage:` prefix for docs
  - `query:` prefix for queries
- **BAAI/bge-m3** · 1024D · top MTEB retrieval

##### Trade-offs
- 🟢 Free to use
- 🟢 No provider rate limits
- 🟢 Data stays in tenant
- 🔴 Slow model download and load times (cold start)
- 🔴 Retrieval quality can be lower than top commercial models
- 🔴 You own runtime compatibility and troubleshooting

##### How to Choose — MTEB
- [huggingface.co/spaces/mteb/leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
- Filter: **Retrieval task** (not overall average)
- Filter: Apache-2.0 license for commercial use
- Always test on YOUR data

### ⚠️ Critical Rule
- **Same model** for storage AND queries
- Mixing models = broken retrieval (silent failure!)

## Step 4 · 🗄️ Vector Store

### Options

#### 🏭 Fabric SQL
- 🟢 Native `VECTOR(768)` column
- 🟢 DiskANN vector index (preview)
- 🟢 `VECTOR_DISTANCE()` cosine search
- 🟢 Full T-SQL analytics alongside vectors
- 🟢 Best fit for Fabric-native architecture
- 🔴 No full-text search (CONTAINS/FREETEXT) support
- 🔴 Cannot do native hybrid search (vector + keyword)
- 🔴 Platform error 22607 for FULLTEXTCATALOG features

#### ☁️ Azure AI Search
- 🟢 Quick to set up
- 🟢 Automated chunking support
- 🟢 Hybrid search with semantic ranking
- 🟢 HNSW ANN index for fast retrieval
- 🟢 Fully managed service
- 🔴 Cost can scale quickly with volume
- 🔴 No rich SQL analytics layer

#### 🐘 PostgreSQL + pgvector ⭐ Recommended for Stable, Proven Technology
- 🟢 **HNSW index** (stable, GA — preferred for production)
- 🟢 **IVFFlat index** (stable, GA — faster builds, lower memory)
- 🟢 DiskANN support (Azure PostgreSQL Flexible Server only — preview)
- 🟢 Full SQL flexibility and open-source ecosystem
- 🟢 **Hybrid search** support (vector + PostgreSQL full-text search)
- 🟢 Strong portability across cloud and on-premises
- 🟢 Mature, battle-tested in production RAG systems
- 🔴 Self-hosted operational overhead (if not using Azure managed)
- 🔴 Not native in Fabric architecture

#### 🌍 Azure Cosmos DB
- 🟢 Global distribution and low-latency reads
- 🟢 Vector support in MongoDB vCore and NoSQL APIs
- 🟢 Good for multi-region apps
- 🔴 Higher cost profile
- 🔴 NoSQL model adds complexity for SQL-first teams

#### 🟡 Elasticsearch
- 🟢 Strong hybrid search (BM25 + vector)
- 🟢 HNSW-based kNN support
- 🟢 Mature ecosystem for relevance tuning and observability
- 🔴 Additional cluster operations and tuning
- 🔴 Licensing and managed pricing can be complex
- 🔴 Not Fabric-native; integration adds architecture overhead

#### 🗃️ Azure SQL Database ⭐ Recommended for Native Hybrid Search
- 🟢 DiskANN vector indexing (private preview)
- 🟢 Supports up to 16,000 dimensions (with product quantization)
- 🟢 Full T-SQL ecosystem with stored procedures, triggers, transactions
- 🟢 **Full-text search support** (CONTAINS, FREETEXT, FULLTEXTCATALOG)
- 🟢 **Native hybrid search** (vector + keyword with RRF fusion)
- 🟢 Best for T-SQL-first teams needing hybrid search
- 🔴 DiskANN still in preview; not generally available yet
- 🔴 Not Fabric-native; requires external database connection

### Index Types

#### Flat Scan (Exact kNN)
- Exact · O(n) · fine to ~50k vectors
- Brute-force search with 100% recall
- Fallback when DiskANN not available

#### IVFFlat
- Clusters vectors · slight accuracy tradeoff
- Faster builds, lower memory than HNSW
- ✅ Stable, GA feature in standard pgvector
- Used by: pgvector (standard PostgreSQL) · Azure PostgreSQL · Cosmos DB for PostgreSQL

#### HNSW ⭐ Production Standard
- Graph-based · 10–100× faster than flat
- **Preferred index for pgvector** (better recall-speed tradeoff than IVFFlat)
- ✅ Stable, GA feature in standard pgvector
- Used by: AI Search · **pgvector (recommended)** · Azure PostgreSQL · Cosmos DB

#### DiskANN
- Graph-based · optimized for disk storage
- Scales to massive datasets (millions+ of vectors)
- Supports up to 16,000 dimensions (with product quantization)
- ⚠️ **Preview/newer feature** — not GA in most platforms
- Used by: **Azure SQL DB (private preview)** · **Fabric SQL (preview)** · **Azure PostgreSQL Flexible Server (preview)** · Cosmos DB

### Distance Metrics

#### Cosine Distance ⭐ Most Common for RAG
- Measures angle between vectors (ignores magnitude)
- 🟢 Best for text embeddings (direction matters, not length)
- 🟢 Works well with OpenAI and HuggingFace models
- 🟢 Normalized by default for comparison fairness
- 🔴 Not ideal for spatial data where magnitude matters
- Used by: Most RAG systems, Fabric SQL `VECTOR_DISTANCE('cosine', ...)`

#### Euclidean Distance
- Measures straight-line distance in n-dimensional space
- 🟢 Good for normalized image embeddings
- 🟢 Intuitive spatial interpretation
- 🔴 Sensitive to vector magnitude (longer vectors = larger distances)
- 🔴 Can give misleading similarity for text if not normalized
- Used by: Image search, spatial clustering

#### Dot Product
- Measures both angle and magnitude
- 🟢 Fastest computation (no square root)
- 🟢 Equivalent to cosine if vectors are normalized
- 🔴 Biased toward longer vectors if not normalized
- 🔴 Less common in production RAG systems
- Used by: Performance-critical scenarios with normalized embeddings


## Step 5 · 🖥️ End User / Analyst

### 🌐 Rich Web UI
- 🟢 Friendly UX with search, filters, and drill-down
- 🟢 Better for business users and broad adoption
- 🟢 Can add citations, feedback buttons, and guardrails
- 🔴 More engineering effort (frontend + API + auth)
- 🔴 Ongoing app maintenance and release process

### 🧪 Local Tools (Notebook / Python)
- 🟢 Fast to prototype and iterate
- 🟢 Full control over query logic and debugging
- 🟢 Ideal for analysts and experimentation
- 🔴 Less friendly for non-technical users
- 🔴 Limited UX compared to web apps
