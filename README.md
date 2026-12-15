# Domain-Routed Enterprise RAG

A local, zero-API-key **Enterprise RAG** application built with **FastAPI**, **Streamlit**, **ChromaDB**, **Supabase Auth + `pgvector` (RLS)**, **Ollama**, **Cross-Encoder reranking**, **2-Tier Hybrid Guardrails**, and **DeepEval** evaluation.

---

## Architecture

```text
Streamlit UI (Supabase Login + Role Workspace + File Upload + Citations)
        │  Authorization: Bearer <Supabase JWT>
        ▼
FastAPI Backend (/login, /upload, /ask, /health)
  ├── Dependency Injection: Depends(get_current_user) [401] & Depends(require_upload_access) [403]
  ├── Role-Based Routing:
  │     ├── simple_user / manager ('simple_rag') -> User Document Q&A (.pdf/.txt/.md/.csv)
  │     │     └── Supabase pgvector (`user_documents` + Postgres RLS `auth.uid() = user_id`)
  │     └── healthcare_analyst / manager ('covidqa') -> Healthcare Enterprise RAG
  │           ├── Tier 1 Guardrails (< 1 ms): length, greetings, prompt-injection, PII/secrets, out-of-domain keywords
  │           ├── Hybrid Retriever: ChromaDB (`exp_nomic_sent_600_120`, `where={"source": "covidqa"}`)
  │           │     + domain-filtered BM25 + RRF (`fetch_k=15`) + Cross-Encoder (`ms-marco-MiniLM-L-6-v2` -> `top_k=5`)
  │           └── Tier 2 Semantic Guardrail (~2.3s, 0 LLM calls): blocks if top Cross-Encoder score < -5.0
  ├── Grounded Generator: Ollama (`qwen2.5:7b` / `qwen3.5:9b` / `gemma3:12b`, temp=0, `[Passage N]` citations)
  └── Output Guardrails: PII redaction + `[Passage N]` citation warning
```

---

## Key Implemented Features

- **FastAPI Dependency Injection & RBAC (`src/auth.py`, `src/api.py`):**
  - `POST /login` authenticates via **Supabase Auth** (`/auth/v1/token?grant_type=password`).
  - `Depends(get_current_user)` verifies the `Bearer` JWT (`401` if missing/invalid) and enforces role permissions (`403` if `simple_user` queries `covidqa` or `healthcare_analyst` calls `/upload` or `simple_rag`).
  - `app_metadata.role` takes precedence when set in Supabase; falls back to `X-User-Role` when unset for demo convenience.
- **Isolated Knowledge Stores:**
  - **Enterprise `covidqa`:** ChromaDB (`exp_nomic_sent_600_120`, sentence-boundary `600/120` chunks, `where={"source": "covidqa"}`).
  - **User Uploads (`simple_rag`):** **Supabase `pgvector`** (`public.user_documents` 768-dim + `match_user_documents` RPC + Postgres RLS `auth.uid() = user_id`), with local ChromaDB `user_uploads` fallback when Supabase env vars are absent.
- **2-Tier Hybrid Guardrails (`src/guardrails.py`):**
  - **Tier 1 (`0.0s`):** Blocks empty/oversized inputs (`> 2000` chars), greetings, prompt injections, PII/API keys, and out-of-domain keywords before retrieval or generation.
  - **Tier 2 (`~2.3s`):** Cross-Encoder confidence gate (`ms-marco-MiniLM-L-6-v2 < -5.0` logit) blocks paraphrased out-of-domain queries (`-10.90` to `-11.40`) and unanswerable edge cases (`-8.71`) without calling the LLM, while passing valid `covidqa` queries (`+3.10` to `+8.24`).
- **Zero-Leakage Evaluation & Audit (`evals/`):**
  - Evaluated on `15` unseen, stratified `covidqa` test rows (`data/subsets/covidqa_test.csv`, `seed=99`, `0` overlap with `train`) using row-by-row DeepEval metrics and a `qwen2.5:14b` judge.

---

## Evaluation Results (`covidqa`, `n = 15` Unseen Test Rows)

Full audit report: [`evaluation/covidqa_final/README.md`](evaluation/covidqa_final/README.md)

| Metric | Baseline (`7B` judge) | Final (`14B` judge) | Pass Rate (`>= 0.7`) | Audited Ground Truth |
|---|---:|---:|---:|---|
| **Contextual Recall** | `0.6667` | **`0.8400`** (**+0.1733**) | **80.0%** (`12/15`) | **`0.9000`** on `14` answerable rows |
| **Contextual Precision** | `0.5689` | **`0.6870`** (**+0.1181**) | **60.0%** (`9/15`) | **`0.7361`** on `14` answerable rows |
| **Faithfulness** | `0.6556` | **`0.7900`** (**+0.1344**) | **73.3%** (`11/15`) | **0 hallucinations** across all 15 rows |
| **Correctness (`GEval`)** | `0.7533` | `0.5200` | `33.3%` (`5/15`) | **11–12 / 15 (`~73–80%`)** factually accurate |
| **Completeness (`GEval`)** | `0.6400` | `0.5667` | **40.0%** (`6/15`) | **`0.6667`** all 15 / **`0.7692`** on `13` valid rows |

### Why Raw Scores Are Not `1.00`
1. **Unanswerable Dataset Artifact (`id=1271`):** Source passage truncates mid-sentence at 179 chars; negative answers score `0.00` on DeepEval Recall/Precision by definition. Excluding `id=1271`, answerable **Recall = `0.9000`** and **Precision = `0.7361`**.
2. **Underspecified Queries (`id=711`, `id=1428`):** Generic benchmark questions lacking topic keywords across 100+ studies.
3. **Judge Calibration (`7B` vs `14B`):** `qwen2.5:14b` eliminated false `0.00`s from `7B`, though `GEval` still penalized 5 factually accurate shorter answers in `Correctness`.

---

## Tech Stack

- **LLM & Embeddings:** Ollama (`qwen2.5:7b`, `qwen3.5:9b`, `gemma3:12b`, `qwen2.5:14b`, `nomic-embed-text`)
- **Vector Stores:** ChromaDB (domain-filtered `covidqa`), Supabase Postgres + `pgvector` with RLS (`simple_rag` user uploads)
- **Retrieval & Reranking:** Dense + BM25 + RRF fusion, `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Backend, Auth & UI:** FastAPI (`Depends`), Pydantic, Supabase Auth (JWT), Streamlit, `pypdf`
- **Evaluation:** DeepEval (`ContextualRecall`, `ContextualPrecision`, `Faithfulness`, `GEval`)

---

## Run Locally

### 1. Install Dependencies & Environment Variables
```powershell
pip install -r requirements.txt
```
Copy `.env.example` to `.env` and set:
```env
SUPABASE_URL=https://<your-project>.supabase.co
SUPABASE_ANON_KEY=<your-anon-key>
```
Run the SQL in `src/supabase_store.py` (`SUPABASE_SCHEMA_SQL`) in your Supabase SQL Editor to create `public.user_documents`, RLS policies, and `match_user_documents`.

### 2. Start FastAPI Backend & Streamlit UI
```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000
streamlit run src/app.py
```

### 3. Run Tests & Evaluations
```powershell
python -m unittest discover -s tests -v
python -m evals.eval_recall --collection exp_nomic_sent_600_120 --domain covidqa --source-filter covidqa --fetch-k 15 --top-k 5 --judge-model qwen2.5:14b --out-dir evaluation/covidqa_final
```

---

## Future Roadmap
- Expand domain-routed pipelines and evaluations to **Financial (`finqa`)** and **Technical Support (`techqa`)** datasets.
