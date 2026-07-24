# Module 4 — Retrieval-Augmented Generation (RAG)
## Hands-On Lab Package

**Days 7–11 | Intermediate–Advanced | 5 exercises, ~15–20 min each**

This module builds a complete RAG pipeline from the ground up across four exercises: ingest → chunk → embed → retrieve → (hybrid search) → rerank → generate. Exercises 1, 3, and 4 call Azure OpenAI and/or download small embedding models; Exercise 2 is pure local logic with no dependencies beyond the standard library.

```
module4_labs/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   ├── rag_corpus.csv                 (Exercises 1, 3, 4, 5 — shared banking knowledge base)
│   ├── rag_queries.csv                (Exercises 1, 3, 4 — shared test queries + relevance labels)
│   ├── hyde_queries.csv               (Exercise 5 — deliberately vague conversational queries)
│   └── fee_schedule_document.txt      (Exercise 2 — document with an embedded table)
└── exercises/
    ├── 01_Basic_RAG_Pipeline.md        + 01_basic_rag_pipeline.py
    ├── 02_Chunking_Strategies.md       + 02_chunking_strategies.py
    ├── 03_Hybrid_Search_RRF.md         + 03_hybrid_search_rrf.py
    ├── 04_Reranking_MRR.md             + 04_reranking_mrr.py
    └── 05_HyDE_Query_Rewriting.md      + 05_hyde_query_rewriting.py
```

| # | Exercise | Theory Topic | Needs |
|---|----------|--------------|-------|
| 1 | End-to-End Basic RAG Pipeline | 4.1 RAG Architecture / 4.4 Embedding Models / 4.9 Grounded Generation | 1 Azure deployment + embedding model download |
| 2 | Chunking Strategy Comparison | 4.3 Chunking Strategies | Nothing — pure local logic |
| 3 | Hybrid Search with RRF | 4.6 Semantic/Keyword/Hybrid Search | 1 Azure deployment (not used directly, but same `.env`) + embedding model download |
| 4 | Reranking Pipeline with MRR | 4.8 Reranking, Filtering, Retrieval Optimisation | Embedding model + cross-encoder reranker download (no Azure call) |
| 5 | Query Rewriting with HyDE | 4.7 Query Rewriting, Query Expansion, Query Decomposition | 1 Azure deployment (generates hypothetical answers) + embedding model download |

**A note on the vector store:** Exercise 1 uses a small in-memory numpy-based vector store instead of a dedicated vector database (ChromaDB, FAISS, Azure AI Search). The retrieval *logic* — embed, store, cosine-similarity search — is identical to what those tools do internally; swapping in a real vector database later changes the storage layer, not the underlying RAG concept you're learning here. Similarly, Exercise 3 builds Reciprocal Rank Fusion by hand rather than using Azure AI Search's built-in hybrid mode, and Exercise 5 builds HyDE's generate-then-embed logic directly rather than through a framework — in each case, the goal is understanding the mechanism before reaching for the managed/framework version.

---

## Quick Start (TL;DR)

```bash
python -m venv module4-env && source module4-env/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your Azure OpenAI credentials — see below
python exercises/01_basic_rag_pipeline.py   # safe first run — no API calls, no downloads
```

---

## One-Time Environment Setup

### 1. Create and activate a virtual environment
```bash
python -m venv module4-env
source module4-env/bin/activate        # Windows: module4-env\Scripts\activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set up Azure OpenAI (needed for Exercises 1 and 3; Exercise 4 doesn't call Azure at all)

If you already have a resource from an earlier module, reuse it — this module only needs **one** deployment.

**3.1 — Create the resource** (skip if you already have one):
- [Azure Portal](https://portal.azure.com) → search **"Azure OpenAI"** → **Create**
- Fill in Subscription / Resource group / Region / Name / Pricing tier (Standard S0)
- **Review + Create** → **Create** → **Go to resource**

**3.2 — Check what's actually deployable, then deploy it:**
> ⚠️ Azure's available models have been changing rapidly through 2026 — check live rather than trusting a specific name from any guide.
1. Resource → **Go to Azure AI Foundry portal** → **Deployments** → **+ Create new deployment**
2. Filter **Deployment type** to **Standard**, see what's actually selectable
3. Pick any available chat model — **Deployment name:** e.g. `rag-deploy`
4. Wait for **"Succeeded"**

Every script in this module that sets `temperature` has an automatic fallback if your deployment rejects it (reasoning models) — you don't need to worry about which type of model you end up with.

**3.3 — Get credentials:** resource → **Keys and Endpoint** → copy **KEY 1** and the **Endpoint**.

**3.4 — Configure `.env`:**
```bash
cp .env.example .env
```
```
AZURE_OPENAI_API_KEY=your-key-here
AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=rag-deploy
AZURE_OPENAI_API_VERSION=2024-10-21
```

### 4. First-run downloads (automatic, no action needed)

Exercises 1, 3, and 4 download small pre-trained models automatically the first time they run:
- `all-MiniLM-L6-v2` (~80MB) — the sentence embedding model, used in Exercises 1, 3, 4
- `cross-encoder/ms-marco-MiniLM-L-6-v2` (~80MB) — the reranker, used in Exercise 4 only

Both are cached after the first download — subsequent runs are fast.

---

## Running the Exercises

Run from the **project root** (`module4_labs/`), not from inside `exercises/`:

```bash
python exercises/01_basic_rag_pipeline.py
python exercises/02_chunking_strategies.py
python exercises/03_hybrid_search_rrf.py
python exercises/04_reranking_mrr.py
python exercises/05_hyde_query_rewriting.py
```

If Azure OpenAI isn't configured yet, Exercises 1, 3, and 5 print a clear warning and exit cleanly. Exercises 2 and 4 don't need Azure at all and will run regardless.

---

## Editing the Datasets

Every script reads its data from `data/` — nothing is hardcoded in the Python files. Add a new knowledge base document, a new test query, or edit the fee schedule document, then re-run. No code changes needed.

---

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `[WARNING] Azure OpenAI not configured — missing: ...` | Complete Step 3 above — `.env` isn't filled in yet. |
| Slow or failed first run of Exercise 1, 3, or 4 | First run downloads the embedding model (~80MB) and, for Exercise 4, the reranker too. Check your internet connection; subsequent runs use the local cache and are fast. |
| `AuthenticationError` / `401` | Check `AZURE_OPENAI_API_KEY` / `AZURE_OPENAI_ENDPOINT` are copied exactly from **Keys and Endpoint**. |
| `ServiceModelDeprecating` when creating a deployment | The model you picked can't be newly deployed anymore. Filter to **Standard** in Azure AI Foundry and pick from what's actually selectable. |
| `BadRequestError` mentioning `temperature` | Should be handled automatically by every script that calls Azure OpenAI in this module — if you still see this, you may be running an older copy. |
| `NotFoundError` / `404` referencing the model name | You're passing the **model name** instead of the **deployment name** in `.env`. |
| `ModuleNotFoundError` for any package | Confirm your virtual environment is activated, then re-run `pip install -r requirements.txt`. |

---

## Suggested Pacing (fits across the Days 7–11 sessions)

| Time | Activity |
|------|----------|
| 0–5 min | Environment + `.env` check |
| 5–25 min | Exercise 1 — Basic RAG Pipeline |
| 25–40 min | Exercise 2 — Chunking Strategy Comparison |
| 40–60 min | Exercise 3 — Hybrid Search with RRF |
| 60–80 min | Exercise 4 — Reranking with MRR |
| 80–100 min | Exercise 5 — Query Rewriting with HyDE |

Instructors: with 5 exercises, this module runs longer than others — the original curriculum explicitly notes Module 4's options "are designed to chain together if the audience is advanced and time allows," so consider treating Exercise 5 (HyDE) as optional/take-home for less advanced cohorts, or dropping Exercise 4 (Reranking) if time is tight, since both are marked Advanced. Exercise 2 needs no API calls or model downloads at all, so it's the safest one to run first if the group's Azure access or internet connection is still being sorted out.
